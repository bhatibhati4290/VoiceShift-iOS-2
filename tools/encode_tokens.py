# The 1.12.29 decoder filters invalid UTF-8 on individual BPE fragments.
# Transport raw bytes as ASCII hex and decode only after concatenation.
import base64, pathlib, sys
file = pathlib.Path(sys.argv[1])
rows = []
for row in file.read_bytes().splitlines():
    token, index = row.split()
    raw = base64.b64decode(token)
    safe = base64.b64encode(raw.hex().encode())
    assert bytes.fromhex(base64.b64decode(safe).decode()) == raw
    rows.append(safe + b' ' + index)
assert len(rows) > 50000
file.write_bytes(b'\n'.join(rows)+b'\n')
