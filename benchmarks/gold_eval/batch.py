"""Sequential benchmark arms, keeping timed replays free of other ASR jobs."""
import argparse
import subprocess
import sys
import time

from acquire import DATA, ROOT


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--wait-direct-count",type=int,default=0)
    args=parser.parse_args()
    while len(list((DATA/"results/direct").glob("*.json")))<args.wait_direct_count:
        time.sleep(2)
    if args.wait_direct_count:
        time.sleep(5)
    for arm in ("direct","multilingual","caller","isolation","latency"):
        print("START ARM",arm,flush=True)
        subprocess.run([sys.executable,str(ROOT/"benchmarks/gold_eval/run.py"),arm],cwd=ROOT,check=True)
        print("FINISHED ARM",arm,flush=True)
    subprocess.run([sys.executable,str(ROOT/"benchmarks/gold_eval/score.py")],cwd=ROOT,check=True)
    print("BENCHMARK FINISHED",flush=True)


if __name__=="__main__":
    main()
