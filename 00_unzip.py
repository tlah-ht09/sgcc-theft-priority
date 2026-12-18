import binascii
import struct
import sys
import zlib
from pathlib import Path

# ---------------------------------------------------------------- 설정
# 받은 분할 압축(data.z01, data.z02, data.zip)이 있는 폴더 → 첫 번째 인자로 바꿀 수 있음
SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else Path('data/zip')
OUT = Path('data/raw/data.csv')
PARTS = ['data.z01', 'data.z02', 'data.zip']   # 이 순서로 이어 붙여야 원래 압축 파일이 됨
SIZE = 175_194_613                             # 풀린 data.csv 의 바이트 수
CRC = 0x02E8226B                               # 풀린 data.csv 의 CRC32


# ---------------------------------------------------------------- 실행
# ① 분할 조각을 순서대로 이어 붙인다
#    unzip·zipfile 은 'overlapped entries' 오류가 나서 직접 푼다
blob = b''.join((SRC / p).read_bytes() for p in PARTS)

# ② 첫 번째 파일 머리(PK\x03\x04)를 찾아 압축된 본문 위치를 구한다
start = blob.find(b'PK\x03\x04')
name_len, extra_len = struct.unpack('<HH', blob[start + 26:start + 30])
body = start + 30 + name_len + extra_len

# ③ 본문을 deflate 로 푼다 (wbits=-15 → zip 안의 머리 없는 deflate)
data = zlib.decompressobj(-15).decompress(blob[body:])

# ④ 크기와 CRC 가 맞는지 확인하고 저장한다
crc = binascii.crc32(data) & 0xFFFFFFFF
assert len(data) == SIZE and crc == CRC, f'크기 {len(data):,} / CRC {crc:08x} 가 다름'
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_bytes(data)
print(f'{OUT}  {len(data):,} 바이트  CRC {crc:08x}  확인 완료')
