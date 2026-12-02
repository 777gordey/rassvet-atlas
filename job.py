"""Verify runner access and integrity for an archived minute series."""
import hashlib
import time
from urllib.request import urlopen


def smoke():
    key = "data/futures/um/monthly/klines/BTCUSDT/1m/BTCUSDT-1m-2024-08.zip"
    for host in ("https://data.binance.vision/", "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision/"):
        try:
            start = time.monotonic()
            with urlopen(host + key + ".CHECKSUM", timeout=60) as response:
                expected = response.read().decode().split()[0].lower()
            digest = hashlib.sha256()
            count = 0
            with urlopen(host + key, timeout=60) as response:
                while block := response.read(1024 * 1024):
                    digest.update(block)
                    count += len(block)
            if digest.hexdigest() != expected or not count:
                raise ValueError("archive verification failed")
            print(f"PASS host={host} bytes={count} seconds={time.monotonic()-start:.3f} sha256={expected}")
            return
        except Exception as error:
            print(f"download failed {host} {error}", flush=True)
    raise RuntimeError("Both endpoints failed")


if __name__ == "__main__":
    smoke()
