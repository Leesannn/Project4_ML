"""Bosch 생산 라인 불량 분류를 위한 학습·평가·시각화 코드.

설치: python -m pip install "scikit-learn>=1.4" pandas numpy matplotlib
실행: python bosch_failure_baseline.py --data-dir "<Bosch 데이터 폴더>"
실행 옵션: python bosch_failure_baseline.py --help
"""

import argparse
import base64
from html import escape
from io import BytesIO
import json
from pathlib import Path
import re

import matplotlib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits

matplotlib.use("Agg")
import matplotlib.pyplot as plt


SEED = 42
ID, LABEL = "Id", "Response"
KINDS = ("numeric", "date", "categorical")
COLUMN_PATTERN = re.compile(r"(L\d+_S\d+)_[FD]\d+")
SPLIT_LABELS = dict(fit="학습", validation="검증", holdout="최종 평가")
DATA_DIR = "data"
MODEL_DIR = "model_selection"
EVALUATION_DIR = "evaluation"


def csv_path(root, name):
    path = root / name
    if path.is_dir():
        path /= name  # 다운로드 폴더가 CSV 파일과 같은 이름인 경우
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def source_schema(root, prefix, stations):
    sources = {}
    for kind in KINDS:
        path = csv_path(root, f"{prefix}_{kind}.csv")
        header = pd.read_csv(path, nrows=0).columns
        if ID not in header or ((LABEL in header) != (prefix == "train" and kind == "numeric")):
            raise ValueError(f"Id/Response 구조를 확인하세요: {path}")
        groups = {}
        for column in header.drop([ID, LABEL], errors="ignore"):
            match = COLUMN_PATTERN.fullmatch(column)
            if not match:
                raise ValueError(f"알 수 없는 Bosch 열 이름: {column}")
            station = match[1]
            if not stations or station in stations:
                groups.setdefault(station, []).append(column)
        sources[kind] = (path, groups)
    found = set().union(*(groups for _, groups in sources.values()))
    if stations and stations - found:
        raise ValueError(f"파일에 없는 스테이션: {', '.join(sorted(stations - found))}")
    if not sources["numeric"][1]:
        raise ValueError("선택한 스테이션에 수치형 변수가 없습니다.")
    return sources


def chunks(path, columns, size, dtype):
    return pd.read_csv(
        path, usecols=[ID, *columns], dtype={ID: "int64", **dict.fromkeys(columns, dtype)},
        chunksize=size,
    )


def make_splits(answers, max_train_negatives):
    fit, held = train_test_split(answers, test_size=0.4, stratify=answers, random_state=SEED)
    validation, holdout = train_test_split(held, test_size=0.5, stratify=held, random_state=SEED)
    if max_train_negatives:
        normal = fit[fit == 0]
        normal = normal.sample(n=min(len(normal), max_train_negatives), random_state=SEED)
        fit = pd.concat([normal, fit[fit == 1]])
    return {name: y.sort_index() for name, y in zip(SPLIT_LABELS, (fit, validation, holdout))}


def place_rows(target, seen, wanted_ids, rows):
    positions = wanted_ids.get_indexer(rows.index)
    if (positions < 0).any() or rows.index.has_duplicates or seen[positions].any():
        raise ValueError("CSV에서 중복되었거나 예상하지 못한 Id를 발견했습니다.")
    target[positions] = rows.to_numpy(dtype=np.float32)
    seen[positions] = True


def point_biserial(values, labels):
    """이진 레이블과의 상관계수 절댓값. 상수 열은 0점."""
    delta = values[labels == 1].mean(axis=0) - values[labels == 0].mean(axis=0)
    stdev = values.std(axis=0)
    return np.divide(
        np.abs(delta) * np.sqrt(labels.mean() * (1 - labels.mean())),
        stdev, out=np.zeros_like(delta), where=stdev > 0,
    )


def rank_numeric_columns(source, fit_answers, count, size):
    """학습용 정답만 사용해 수치 값과 결측 여부의 신호를 비교한다."""
    path, groups = source
    columns = [column for group in groups.values() for column in group]
    normal = fit_answers[fit_answers == 0]
    sample = pd.concat([
        normal.sample(n=min(len(normal), 30_000), random_state=SEED),
        fit_answers[fit_answers == 1],
    ]).sort_index()
    values = np.empty((len(sample), len(columns)), dtype=np.float32)
    seen = np.zeros(len(sample), dtype=bool)
    for chunk in chunks(path, columns, size, "float32"):
        chunk = chunk.set_index(ID)
        place_rows(values, seen, sample.index, chunk.loc[chunk.index.isin(sample.index), columns])
    if not seen.all():
        raise ValueError("수치형 CSV에서 변수 선별용 학습 Id 일부를 찾지 못했습니다.")
    frame = pd.DataFrame(values, columns=columns)
    value_signal = point_biserial(frame.fillna(frame.median()).fillna(0).to_numpy(), sample.to_numpy())
    missing_signal = point_biserial(np.isnan(values).astype(np.float32), sample.to_numpy())
    ranking = pd.DataFrame({"column": columns, "value_signal": value_signal, "missing_signal": missing_signal})
    ranking["score"] = np.maximum(value_signal, missing_signal)
    ranking = ranking.sort_values(["score", "column"], ascending=[False, True], ignore_index=True)
    ranking["selected"] = np.arange(len(ranking)) < count
    return ranking


def station_features(block, groups, kind):
    if kind == "categorical":
        return pd.DataFrame({
            f"{station}_category_count": block[columns].notna().sum(axis=1)
            for station, columns in groups.items()
        }, index=block.index)

    starts = pd.DataFrame({station: block[columns].min(axis=1) for station, columns in groups.items()})
    first = starts.min(axis=1)
    offsets = starts.sub(first, axis=0).add_suffix("_relative_start")
    offsets["process_duration"] = block.max(axis=1) - first
    offsets["stations_with_time"] = starts.notna().sum(axis=1)
    return offsets


def load_features(sources, ids, numeric_columns, size):
    parts = []
    for kind, (path, groups) in sources.items():
        raw = numeric_columns if kind == "numeric" else [col for cols in groups.values() for col in cols]
        if not raw:
            continue
        print(f"{path.name} 특성 계산 중…", flush=True)
        seen = np.zeros(len(ids), dtype=bool)
        matrix = None
        for block in chunks(path, raw, size, "object" if kind == "categorical" else "float32"):
            block = block.set_index(ID)
            block = block.loc[block.index.isin(ids), raw]
            if block.empty:
                continue
            if kind != "numeric":
                block = station_features(block, groups, kind)
            if matrix is None:
                matrix = np.empty((len(ids), block.shape[1]), dtype=np.float32)
                names = block.columns
            place_rows(matrix, seen, ids, block)
        if not seen.all():
            raise ValueError(f"{path.name}에서 필요한 Id {int((~seen).sum()):,}개가 빠졌습니다.")
        parts.append(pd.DataFrame(matrix, columns=names, index=ids, copy=False))
    X = pd.concat(parts, axis=1)
    # 시험지에서는 수치/시간 결측을 NaN으로 유지한다.
    # 숫자 Id는 원본 행을 연결하는 데만 쓴다.
    return X


def candidates(jobs):
    for depth in (3, 5, 8, 12):
        for weight in (None, "balanced"):
            params = dict(max_depth=depth, min_samples_leaf=10, class_weight=weight)
            yield "DecisionTree", params, DecisionTreeClassifier(**params, random_state=SEED)
    for depth in (8, 14):
        params = dict(n_estimators=80, max_depth=depth, min_samples_leaf=10, class_weight="balanced_subsample")
        yield "RandomForest", params, RandomForestClassifier(**params, random_state=SEED, n_jobs=jobs)
    for leaves in (15, 31):
        params = dict(max_leaf_nodes=leaves, max_iter=100, learning_rate=0.1, class_weight=None)
        # 일부 scikit-learn 버전의 구간화는 값이 전부 NaN인 열에서 실패한다.
        model = make_pipeline(
            SimpleImputer(strategy="constant", fill_value=-1_000_000, keep_empty_features=True),
            HistGradientBoostingClassifier(**params, early_stopping=False, random_state=SEED),
        )
        yield "HistGradientBoosting", params, model


def threshold_curve(y, probabilities):
    precision, recall, thresholds = precision_recall_curve(y, probabilities)
    # 마지막 정밀도·재현율 값은 대응하는 임계값이 없다.
    precision, recall = precision[:-1], recall[:-1]
    total = precision + recall
    f1 = np.divide(2 * precision * recall, total, out=np.zeros_like(total), where=total > 0)
    best = int(np.lexsort((thresholds, precision, f1))[-1])
    return thresholds, f1, best


def metrics(y, pred):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "f1": f1_score(y, pred, zero_division=0),
        "precision": float(tp / (tp + fp)) if tp + fp else 0.0,
        "recall": float(tp / (tp + fn)) if tp + fn else 0.0,
        "mcc": matthews_corrcoef(y, pred),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def tune(X_fit, y_fit, X_validation, y_validation, jobs):
    best_key = (-1.0, -1.0)
    comparisons = []
    with threadpool_limits(limits=jobs):
        for number, (name, params, model) in enumerate(candidates(jobs), 1):
            model.fit(X_fit, y_fit)
            scores = model.predict_proba(X_validation)[:, 1]
            thresholds, f1, best = threshold_curve(y_validation, scores)
            threshold = float(thresholds[best])
            result = metrics(y_validation, scores >= threshold)
            ap = average_precision_score(y_validation, scores)
            key = (result["f1"], ap)
            comparisons.append(dict(
                candidate=number, model=name, parameters=json.dumps(params, sort_keys=True),
                threshold=threshold, f1_at_050=f1_score(y_validation, scores >= 0.5, zero_division=0),
                average_precision=ap, **result,
            ))
            print(f"[{number:02}] {name} {params}  F1={result['f1']:.4f}, threshold={threshold:.6g}", flush=True)
            if key > best_key:
                best_key = key
                winner = dict(candidate=number, model=name, parameters=params, threshold=threshold)
                best_model, best_curve = model, (thresholds, f1, best)
    table = pd.DataFrame(comparisons).sort_values(
        ["f1", "average_precision", "candidate"], ascending=[False, False, True], ignore_index=True,
    )
    return best_model, winner, table, best_curve


def write_csv(frame, path, **kwargs):
    frame.to_csv(path, index=False, encoding="utf-8-sig", **kwargs)


def hyperparameter_table(validation):
    settings = validation["parameters"].map(json.loads)
    parameters = pd.DataFrame(settings.tolist(), index=validation.index)
    integer_parameters = ["max_depth", "min_samples_leaf", "n_estimators", "max_leaf_nodes", "max_iter"]
    columns = ["max_depth", "min_samples_leaf", "class_weight", "n_estimators",
               "max_leaf_nodes", "max_iter", "learning_rate"]
    parameters = parameters.reindex(columns=columns).astype(dict.fromkeys(integer_parameters, "Int64"))
    parameters["class_weight"] = parameters["class_weight"].fillna("미적용")
    comparison = pd.concat([
        validation[["candidate", "model"]], parameters,
        validation[["f1_at_050", "threshold", "f1", "average_precision"]],
    ], axis=1)
    comparison.insert(0, "rank", np.arange(1, len(comparison) + 1))
    return comparison


def hyperparameter_section(comparison):
    labels = {"rank": "검증 순위", "candidate": "실험 번호", "model": "모델",
              "f1_at_050": "F1 (0.50)", "threshold": "선택 기준선", "f1": "검증 F1", "average_precision": "AP"}
    table = comparison.rename(columns=labels).to_html(
        index=False, float_format=lambda n: f"{n:.6g}", na_rep="—",
    )
    return f"""<section id="hyperparameters"><h2>하이퍼파라미터 비교표</h2>
<p>검증 F1 내림차순으로 정렬했습니다. 첫 행이 선택된 설정입니다. 각 모델에 해당하는 설정값을 표시합니다.</p>
<div class="scroll">{table}</div><p><a href="{MODEL_DIR}/hyperparameter_results.csv">하이퍼파라미터 비교표 CSV</a></p></section>"""


def result_files_section(export_splits):
    split_files = ""
    if export_splits:
        rows = "\n".join(
            f'<li>{label} · <a href="{DATA_DIR}/{name}/X_{name}.csv.gz">시험지 X</a> · '
            f'<a href="{DATA_DIR}/{name}/y_{name}.csv">정답지 y</a></li>'
            for name, label in SPLIT_LABELS.items()
        )
        split_files = f"\n<h3>시험지와 정답지</h3>\n<ul>\n{rows}\n</ul>"
    return f"""<section id="result-files"><h2>결과 파일</h2>
<p><a href="{MODEL_DIR}/validation_models.csv">설정별 비교표</a> ·
<a href="{EVALUATION_DIR}/holdout_metrics.csv">최종 평가표</a> · <a href="{DATA_DIR}/data_summary.csv">데이터 분포표</a> ·
<a href="{MODEL_DIR}/numeric_ranking.csv">수치 변수 선별표</a> · <a href="{MODEL_DIR}/best_settings.json">선택 모델 설정</a></p>{split_files}
</section>"""


def image_data(fig):
    buffer = BytesIO()
    fig.savefig(buffer, format="png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def make_charts(summary, curve, evaluation):
    fig, ax = plt.subplots(figsize=(7, 2.9), layout="constrained")
    labels = ["All labeled", "Fit (used)", "Validation", "Holdout"]
    rates = summary["defect_rate"] * 100
    bars = ax.barh(labels, rates, color=["#7b94aa", "#1c7d79", "#487bb1", "#487bb1"])
    ax.invert_yaxis()
    ax.bar_label(bars, labels=[f"{rate:.2f}%" for rate in rates], padding=7)
    ax.set(xlabel="Actual defects among parts (%)", xlim=(0, rates.max() * 1.22))
    distribution_plot = image_data(fig)

    thresholds, f1, best = curve
    fig, ax = plt.subplots(figsize=(7, 2.9), layout="constrained")
    plot_x, plot_f1 = np.r_[0.0, thresholds], np.r_[f1[0], f1]
    if thresholds[-1] < 1:
        plot_x, plot_f1 = np.r_[plot_x, 1.0], np.r_[plot_f1, 0.0]
    ax.step(plot_x, plot_f1, where="pre", color="#225789", linewidth=1.5)
    ax.axvline(0.5, color="#8795a3", linestyle="--", label="Default 0.50")
    ax.scatter(thresholds[best], f1[best], color="#cf6436", zorder=5,
               label=f"Selected {thresholds[best]:.6g} / F1 {f1[best]:.4f}")
    ax.set(xlabel="Defect probability threshold", ylabel="Validation F1", xlim=(-0.01, 1.01),
           ylim=(0, min(1.03, max(0.1, f1[best] * 1.2))))
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.01), ncol=2, frameon=False)
    threshold_plot = image_data(fig)

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.5), layout="constrained")
    for ax, (_, row), title in zip(axes, evaluation.iloc[1:].iterrows(), ("Default 0.50", "Selected threshold")):
        matrix = row[["tn", "fp", "fn", "tp"]].to_numpy(dtype=int).reshape(2, 2)
        ratios = matrix / matrix.sum(axis=1, keepdims=True)
        ax.imshow(ratios, cmap="Blues", vmin=0, vmax=1)
        for r, c in np.ndindex(2, 2):
            ax.text(c, r, f"{matrix[r, c]:,}\n{ratios[r, c]:.1%}", ha="center", va="center",
                    color="white" if ratios[r, c] > 0.55 else "#17334e", fontsize=10)
        ax.set(title=title, xlabel="Predicted", ylabel="Actual", xticks=[0, 1], yticks=[0, 1],
               xticklabels=["Normal", "Defect"], yticklabels=["Normal", "Defect"])
    return distribution_plot, threshold_plot, image_data(fig)


def report(output, summary, validation, hyperparameters, evaluation, settings, curve, export_splits):
    distribution, threshold, confusion = make_charts(summary, curve, evaluation)
    labels = {
        "split": "데이터 구분", "parts": "전체 건수", "normal": "정상 건수", "defect": "불량 건수",
        "defect_rate": "불량 비율", "model": "모델", "parameters": "학습 설정", "threshold": "판정 기준선",
        "f1": "F1", "f1_at_050": "F1 (0.50)", "precision": "정밀도", "recall": "재현율",
        "mcc": "MCC", "average_precision": "AP", "rule": "판정 방식", "candidate": "실험 번호",
        "tn": "TN", "fp": "FP", "fn": "FN", "tp": "TP",
    }
    data_table = summary.copy()
    data_table["defect_rate"] = data_table["defect_rate"].map("{:.2%}".format)
    validation_table = validation.drop(columns="parameters")
    selected = evaluation.iloc[-1]
    params = escape(json.dumps(settings["parameters"], ensure_ascii=False, sort_keys=True))
    station_scope = escape(", ".join(settings["stations"]) or "전체 스테이션")
    data_html, valid_html, eval_html = [
        frame.rename(columns=labels).to_html(index=False, float_format=lambda n: f"{n:.6g}", na_rep="—")
        for frame in (data_table, validation_table, evaluation)
    ]
    html = f"""<!doctype html>
<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Bosch 생산 라인 불량 분류</title>
<style>
:root {{ color: #162e44; background: #eef3f7; font-family: 'Malgun Gothic', system-ui, sans-serif; }}
body {{ margin: 0; padding: 30px 18px; }} main {{ max-width: 1140px; margin: auto; }}
header, section {{ padding: 24px; background: white; margin-bottom: 16px; border-radius: 12px; }}
header {{ border-top: 5px solid #1c7d79; }} h1, h2 {{ margin-top: 0; }} p {{ line-height: 1.65; }}
.stats {{ display: flex; gap: 28px; flex-wrap: wrap; margin-block: 16px; }}
.stats strong {{ display: block; font-size: 1.4rem; margin-top: 5px; color: #165f62; }}
.scroll {{ overflow-x: auto; }} table {{ border-collapse: collapse; width: 100%; font-size: .9rem; }}
th, td {{ border-bottom: 1px solid #dfebf3; text-align: right; padding: 9px; }}
th {{ background: #e7f0f7; white-space: nowrap; }} th:first-child, td:first-child {{ text-align: left; }}
#hyperparameters tbody tr:first-child, #validation tbody tr:first-child, #holdout tbody tr:last-child {{ background: #e8f7f2; font-weight: 700; }}
img {{ display: block; max-width: 100%; height: auto; margin-top: 18px; }}
code {{ overflow-wrap: anywhere; }} a {{ color: #245c8a; }}
</style></head><body><main>
<header><h1>Bosch 생산 라인 불량 분류</h1>
<div class="stats"><div>선택 모델<strong>{escape(settings['model'])}</strong></div>
<div>불량 판정 기준선<strong>{settings['threshold']:.9g}</strong></div>
<div>최종 평가 F1<strong>{selected['f1']:.4f}</strong></div></div>
<p>학습 설정 <code>{params}</code></p><p>사용 범위 {station_scope} · 입력 특성 {settings['feature_count']:,}개</p></header>
<section><h2>데이터 분포</h2>
<p>정답은 <code>Response</code>입니다. 학습·검증·최종 평가는 60%·20%·20% 층화 무작위 분할을 사용합니다.
정상 건수 제한은 학습에만 적용됩니다. 검증과 최종 평가에는 분할된 행을 모두 사용합니다.</p>
<div class="scroll">{data_html}</div><img src="data:image/png;base64,{distribution}" alt="데이터 구분별 불량 비율"></section>
{hyperparameter_section(hyperparameters)}
<section id="validation"><h2>검증용 데이터 모델 비교</h2>
<p>각 설정의 불량 확률을 기준으로 가능한 판정 기준선의 F1을 비교했습니다. 모델 간 F1이 같으면 AP가 높은 설정을 선택합니다.</p>
<div class="scroll">{valid_html}</div><img src="data:image/png;base64,{threshold}" alt="선택 모델의 기준선별 검증 F1"></section>
<section id="holdout"><h2>최종 평가 혼동행렬</h2>
<p>선택을 마친 모델과 기준선을 독립 평가용 데이터에 적용했습니다. 각 셀의 비율은 실제 클래스별 비율입니다.
FP는 정상 부품에 낸 오경보, FN은 놓친 불량 부품입니다.</p>
<div class="scroll">{eval_html}</div><img src="data:image/png;base64,{confusion}" alt="기본 기준선과 선택 기준선의 최종 평가 혼동행렬"></section>
{result_files_section(export_splits)}
</main></body></html>"""
    (output / "report.html").write_text(html, encoding="utf-8")


def summarize(answers, splits):
    datasets = [("전체 정답 데이터", answers), *((SPLIT_LABELS[name], y) for name, y in splits.items())]
    return pd.DataFrame([
        dict(split=name, parts=len(y), normal=int((y == 0).sum()), defect=int(y.sum()), defect_rate=y.mean())
        for name, y in datasets
    ])


def predict_submission(args, model, settings, num_cols, train_sources, train_ids):
    test_sources = source_schema(args.data_dir, "test", set(settings["stations"]))
    for kind in KINDS:
        if test_sources[kind][1] != train_sources[kind][1]:
            raise ValueError(f"학습용과 제출용 {kind} CSV의 열 구성이 다릅니다.")
    sample = pd.read_csv(csv_path(args.data_dir, "sample_submission.csv"), usecols=[ID], dtype={ID: "int64"})
    test_numeric = pd.read_csv(test_sources["numeric"][0], usecols=[ID], dtype={ID: "int64"})
    ids = pd.Index(sample[ID], name=ID)
    test_ids = pd.Index(test_numeric[ID])
    if not ids.is_unique or not test_ids.is_unique or not ids.sort_values().equals(test_ids.sort_values()):
        raise ValueError("제출 양식과 test_numeric의 Id 집합이 다르거나 중복되어 있습니다.")
    if not ids.intersection(train_ids).empty:
        raise ValueError("학습 데이터와 제출 데이터에 겹치는 Id가 있습니다.")
    X = load_features(test_sources, ids, num_cols, args.chunk_size)
    preds = np.empty(len(ids), dtype=np.uint8)
    with threadpool_limits(limits=args.jobs):
        for start in range(0, len(ids), args.chunk_size):
            stop = start + args.chunk_size
            preds[start:stop] = model.predict_proba(X.iloc[start:stop])[:, 1] >= settings["threshold"]
    write_csv(sample.assign(Response=preds), args.output_dir / "submission.csv")


def parse_args():
    parser = argparse.ArgumentParser(description="Bosch 불량 분류 모델의 학습 설정과 F1 기준선을 찾습니다.")
    parser.add_argument("--data-dir", type=Path, default=Path.home() / "Desktop" / "4차 프로젝트")
    parser.add_argument("--output-dir", type=Path, default=Path.cwd() / "bosch_results")
    parser.add_argument("--stations", nargs="+", help="예측에 사용할 스테이션 목록 (예: L0_S0 L0_S1)")
    parser.add_argument("--numeric-features", type=int, default=64, help="선택할 최대 수치형 변수 수")
    parser.add_argument("--chunk-size", type=int, default=10_000, help="한 번에 읽을 CSV 행 수")
    parser.add_argument("--max-train-negatives", type=int, default=150_000, help="학습용 정상 최대 건수 (0이면 모두 사용)")
    parser.add_argument("--jobs", type=int, default=1, help="모델 학습에 사용할 작업자 수")
    parser.add_argument("--export-splits", action="store_true", help="분할별 시험지 X와 정답지 y를 저장")
    parser.add_argument("--predict-test", action="store_true", help="외부 test 파일로 submission.csv도 생성")
    args = parser.parse_args()
    if min(args.numeric_features, args.chunk_size, args.jobs) < 1 or args.max_train_negatives < 0:
        parser.error("변수 수, 청크 크기, 작업자 수는 양수, 학습용 정상 건수는 0 이상으로 입력하세요.")
    return args


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stations = set(args.stations or [])
    sources = source_schema(args.data_dir, "train", stations)
    answer_table = pd.read_csv(sources["numeric"][0], usecols=[ID, LABEL], dtype={ID: "int64", LABEL: "int8"})
    answers = answer_table.set_index(ID)[LABEL]
    if not answers.index.is_unique:
        raise ValueError("train_numeric.csv의 Id가 중복되어 있습니다.")
    if set(answers.unique()) != {0, 1} or answers.value_counts().min() < 5:
        raise ValueError("Response는 0/1이어야 하며 분할별 평가를 위해 클래스마다 최소 5행이 필요합니다.")
    splits = make_splits(answers, args.max_train_negatives)
    print("학습용 데이터에서 수치 변수 선별 중…", flush=True)
    ranking = rank_numeric_columns(sources["numeric"], splits["fit"], args.numeric_features, args.chunk_size)
    numeric_columns = ranking.loc[ranking["selected"], "column"].tolist()
    selected_ids = splits["fit"].index.append([splits["validation"].index, splits["holdout"].index])
    X = load_features(sources, selected_ids, numeric_columns, args.chunk_size)
    # selected_ids 순서에 맞춰 시험지와 정답지를 정렬한다.
    end_fit = len(splits["fit"])
    end_valid = end_fit + len(splits["validation"])
    sheets = dict(fit=X.iloc[:end_fit], validation=X.iloc[end_fit:end_valid], holdout=X.iloc[end_valid:])

    model, settings, validation, curve = tune(
        sheets["fit"], splits["fit"], sheets["validation"], splits["validation"], args.jobs,
    )
    y_eval = splits["holdout"]
    with threadpool_limits(limits=args.jobs):
        probabilities = model.predict_proba(sheets["holdout"])[:, 1]
    evaluation = pd.DataFrame([
        dict(rule="전부 정상", threshold=np.nan, **metrics(y_eval, np.zeros(len(y_eval), dtype=np.uint8))),
        dict(rule="기본 기준선", threshold=0.5, **metrics(y_eval, probabilities >= 0.5)),
        dict(rule="선택 기준선", threshold=settings["threshold"], **metrics(y_eval, probabilities >= settings["threshold"])),
    ])
    summary = summarize(answers, splits)
    settings.update(
        seed=SEED, stations=sorted(stations), feature_count=X.shape[1], features=X.columns.tolist(),
        max_train_negatives=args.max_train_negatives, validation_f1=float(validation.iloc[0]["f1"]),
        holdout_f1=float(evaluation.iloc[-1]["f1"]),
    )
    output = args.output_dir
    data_output = output / DATA_DIR
    model_output = output / MODEL_DIR
    evaluation_output = output / EVALUATION_DIR
    for directory in (data_output, model_output, evaluation_output):
        directory.mkdir(exist_ok=True)
    hyperparameters = hyperparameter_table(validation)
    write_csv(summary, data_output / "data_summary.csv")
    write_csv(validation, model_output / "validation_models.csv")
    write_csv(hyperparameters, model_output / "hyperparameter_results.csv")
    write_csv(evaluation, evaluation_output / "holdout_metrics.csv")
    write_csv(ranking, model_output / "numeric_ranking.csv")
    (model_output / "best_settings.json").write_text(json.dumps(settings, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.export_splits:
        for name, y in splits.items():
            split_output = data_output / name
            split_output.mkdir(exist_ok=True)
            write_csv(sheets[name].reset_index(), split_output / f"X_{name}.csv.gz", compression="gzip")
            write_csv(y.reset_index(), split_output / f"y_{name}.csv")
    report(output, summary, validation, hyperparameters, evaluation, settings, curve, args.export_splits)
    if args.predict_test:
        predict_submission(args, model, settings, numeric_columns, sources, answers.index)
    print(f"리포트: {output / 'report.html'}", flush=True)


if __name__ == "__main__":
    main()
