import hashlib, re, sys
bad = [l.split("  ", 1)[1].strip() for l in open("prereg/freeze.txt") if re.match(r"^[0-9a-f]{64}  ", l)
       and hashlib.sha256(open(l.split("  ", 1)[1].strip(), "rb").read()).hexdigest() != l[:64]]
print("all verify" if not bad else "MISMATCH: " + ", ".join(bad))
sys.exit(1 if bad else 0)
