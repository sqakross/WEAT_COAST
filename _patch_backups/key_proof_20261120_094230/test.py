import importlib.util, base64
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives import hashes, serialization
spec=importlib.util.spec_from_file_location("candidate", r"
C:\Users\administrator.WEST\PycharmProjects\WEAT_COAST\_patch_backups\key_proof_20261120_094230\candidate.py
")
m=importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
k=ec.generate_private_key(ec.SECP256R1())
pub=base64.b64encode(k.public_key().public_bytes(serialization.Encoding.DER,serialization.PublicFormat.SubjectPublicKeyInfo)).decode()
challenge=b"A"*32
sig=base64.b64encode(k.sign(challenge,ec.ECDSA(hashes.SHA256()))).decode()
assert m.verify_key_possession(pub,challenge,sig)
assert not m.verify_key_possession(pub,b"B"*32,sig)
assert not m.verify_key_possession(pub,challenge,"invalid")
assert not m.verify_key_possession(pub,b"short",sig)
print("PASS: ECDSA P-256 proof tests")
