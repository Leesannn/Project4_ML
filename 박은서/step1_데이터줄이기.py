# Bosch train 데이터를 줄여서 small_part_<시작행>.csv.gz 로 저장합니다. 원본 CSV는 읽기만 합니다.
# - 불량(Response=1)은 전부, 정상은 10%만 남김 (seed 42)
# - is_test 열: 1이면 시험용 20%, 0이면 공부용 80%
# - train_date에서 제품별 첫/마지막 측정 시각(start_time, end_time)을 뽑아 붙임
#
# 사용법:
#   python step1_데이터줄이기.py <Bosch 데이터 폴더>                 # 전체 한 번에
#   python step1_데이터줄이기.py <Bosch 데이터 폴더> <시작행> <끝행>   # 메모리가 작으면 나눠서
import numpy as np, pandas as pd, os, time, sys
import warnings; warnings.filterwarnings("ignore")

BASE  = sys.argv[1] if len(sys.argv) > 1 else os.path.join("..", "bosch-production-line-performance")
START = int(sys.argv[2]) if len(sys.argv) > 2 else 0
END   = int(sys.argv[3]) if len(sys.argv) > 3 else 1183747

def find_csv(name):
    # 압축을 풀면 "train_numeric.csv\train_numeric.csv" 처럼 폴더 안에 들어가는 경우도 처리
    nested = os.path.join(BASE, name, name)
    return nested if os.path.isfile(nested) else os.path.join(BASE, name)

num_path, date_path = find_csv("train_numeric.csv"), find_csv("train_date.csv")
N = 1183747
rng = np.random.default_rng(42)
u_split = rng.random(N)   # < 0.2 이면 시험용
u_keep  = rng.random(N)   # 정상품은 < 0.1 이면 남김 (10%)

t0 = time.time(); parts = []; pos = START
skip = range(1, START + 1)
num_it  = pd.read_csv(num_path,  chunksize=20000, dtype=np.float32, skiprows=skip, nrows=END-START)
date_it = pd.read_csv(date_path, chunksize=20000, dtype=np.float32, skiprows=skip, nrows=END-START)
for num, dt in zip(num_it, date_it):
    n = len(num); idx = np.arange(pos, pos + n); pos += n
    y = num["Response"].values
    keep = (y == 1) | (u_keep[idx] < 0.1)
    d = dt.drop(columns="Id").values
    num["start_time"] = np.nanmin(d, axis=1)
    num["end_time"]   = np.nanmax(d, axis=1)
    num["is_test"]    = (u_split[idx] < 0.2).astype(np.int8)
    parts.append(num[keep])
    print(pos, round(time.time() - t0), "s", flush=True)

small = pd.concat(parts)
small.to_csv(f"small_part_{START}.csv.gz", index=False, compression="gzip")
print("done", small.shape, int(small.Response.sum()), round(time.time() - t0), "s")
