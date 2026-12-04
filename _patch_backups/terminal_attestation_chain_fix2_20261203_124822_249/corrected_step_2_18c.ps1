& {
    $ErrorActionPreference = "Stop"

    $root = "C:\Users\administrator.WEST\PycharmProjects\WEAT_COAST"
    $python = Join-Path $root ".venv\Scripts\python.exe"
    $report = Join-Path $root "WCCR_TERMINAL_STEP_2_18C.txt"

    if (-not (Test-Path -LiteralPath $python)) {
        Write-Host "RESULT: FAIL - Run on ERP Server" -ForegroundColor Red
        return
    }

    $utf8 = New-Object System.Text.UTF8Encoding($false)

    $code = @'
import sys
import hashlib
import traceback
import importlib.util
from pathlib import Path
from datetime import datetime, timezone, timedelta

from cryptography import x509
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.serialization import (
    Encoding,
    PublicFormat,
    load_der_public_key,
)

root = Path.cwd()

print("WCCR TERMINAL - STEP 2.18C")
print("MODE: FULL REAL CERTIFICATE CHAIN VERIFICATION")
print("=" * 80)
print("PRODUCTION SOURCE MODIFIED: NO")
print("DATABASE MODIFIED: NO")
print("PRODUCTION ACTIVATION: DISABLED")

checks = 0

def require(condition, message):
    global checks

    if not condition:
        raise RuntimeError(message)

    checks += 1
    print("PASS:", message)

checkpoints = {
    "services/terminal_attestation_v1.py":
        "583B01AB069954F27AFA9ED85F7BFD27BE8F90ED26AAC288ECAB57F150A610C3",

    "services/terminal_activation_v1.py":
        "48D37337540679086A2505770692DF4BC1291CDE06AD955F3F1A31D76DE445D7",

    "services/terminal_activation_erp_v1.py":
        "FA575A3295588D1DF976BD0EF9BBE4407868F6C5E555F7C45B4D9253F8449915",

    "mobile_api/enrollment_http_v27.py":
        "6D5B9020D3C222C776C769DCB4E965C10ED743DE15F18EFF6B9F62F1B38052A0",

    "services/mobile_hours_shared_v2.py":
        "B219DB1F4D512383168538503D87433A2F95EC26062FC4520E19195BDA6BF9E9",

    "mobile_api/device_crypto_v2.py":
        "C6DDE5B2D67DF6980F7D987EA2E528AE6E2908F847D86E804182D3F09516A689",

    "services/terminal_erp_bridge_v1.py":
        "0FEF3BDB85EF5D7B66000AFB402EF7F8E4D0E88CF5B8FEE7C4507ECADB5C719A"
}

certificates_hex = [

    # CERT 0 - Android Keystore Key

    """
    308202AB30820250A003020102020101300A06082A8648CE3D040302
    3039310C300A060355040A13035445453129302706035504031320
    6432366566636535393734636635376637393864323037396636373734646631
    301E170D3730303130313030303030305A170D3438303130313030303030305A
    301F311D301B06035504031314416E64726F6964204B657973746F7265204B6579
    3059301306072A8648CE3D020106082A8648CE3D03010703420004
    8F0462B34D0D67066B9C4BFB7623A958595743C8EFB4D354B1BCB7350B6E5DA8
    7BB61F4F25AB03DEF45A8B8339579BD8DC807711AC405331F2622F0C74D2113E
    A38201613082015D300F0603551D0F0101FF04050303078000
    30820148060A2B06010401D6790201110482013830820134
    020200C80A0101020200C80A01010420
    561310C3F8020057B2B5668609A1D5C97F659E28C11886AA5C0761B841DAA5AC
    04003059BF853D08020601A23D9F8BD1
    BF85454904473045311F301D0418
    636F6D2E776363722E66696E6765727072696E7474657374
    02010B31220420
    895AE2A241973153BD024A3F5707BED818E7B7BD2A5612646573BBB7D9D93ACA
    3081A4A1083106020103020102A203020103A30402020100
    A5053103020104AA03020101BF8377020500BF853E03020100
    BF85404C304A0420
    DE149BF860F9D3EC1E9C54D5022F0C1654A46AA0E335A804432C3018A49A9010
    0101FF0A01000420
    37B68837B424F15AEACD00D1AC2AC9B97D46974CF86207EB3343C9B99033BE3E
    BF85410502030249F0BF8542050203031772
    BF854E0602040135288DBF854F0602040134D879
    300A06082A8648CE3D0403020349003046022100
    9BF837CDE347653E88293D1517CF68EBC06032972828D1104A71887D562840D9
    022100
    CC0762871A1BF3681FA46C473BF8CFF8C679C825CA9DDF0A35CEA9B4A52DBFCB
    """,

    # CERT 1 - TEE attestation certificate

    """
    308202873082022DA003020102021100
    D26EFCE5974CF57F798D2079F6774DF1
    300A06082A8648CE3D040302
    302931133011060355040A130A476F6F676C65204C4C43
    311230100603550403130944726F696420434133
    301E170D3236313132393231303335345A
    170D3236313231343032343133355A
    3039310C300A060355040A1303544545
    3129302706035504031320
    6432366566636535393734636635376637393864323037396636373734646631
    3059301306072A8648CE3D020106082A8648CE3D03010703420004
    73A89C3EC080CF7230BA12235884E0B0A00D0C49FC66CBD5D701121BD9BFED52
    DC72B3E068E69B5D05DCAA30931D2B817A2B1E17C9E1086BF25D5B64E7D17FEC
    A382012430820120
    301D0603551D0E04160414C8B28DB2BFBC9BA6961011813153F79F0096EA1C
    301F0603551D23041830168014ED5EEC123A2FB60B1C0008027E43CCEFC89DABA5
    300F0603551D130101FF040530030101FF
    300E0603551D0F0101FF040403020204
    3081BC060A2B06010401D67902011E0481AD
    A30108036354434C05A50168415050524F564544027840
    6630353362613964333336323739616130373736623335656230633337636435
    3437653431303736376465663537376366373962306238626432303764353962
    0368415050524F564544047841
    54434C2F38313839522F53656C656E655F4154543A31352F
    415033412E3234303930352E3031352E41322F34524158
    3A757365722F72656C656173652D6B657973
    06665441424C4554
    300A06082A8648CE3D04030203480030450220
    098B4A7640CF18D62B3EFCFFA6B5E3599C8C19120031D915FD5B1EF2F444A026
    022100
    BD5D45C1F9AFE5C7B626E161E8DD003F3BC5D417C4AF7A6106BCFA775AA07072
    """,

    # CERT 2 - Google Droid CA3

    """
    308202F030820275A0030201020213
    59C8295D36E57369F67FA3602B44995ED65E55
    300A06082A8648CE3D040303
    302931133011060355040A130A476F6F676C65204C4C43
    311230100603550403130944726F696420434132
    301E170D3236313130373035303830335A
    170D3237303131363035303830325A
    302931133011060355040A130A476F6F676C65204C4C43
    311230100603550403130944726F696420434133
    3059301306072A8648CE3D020106082A8648CE3D03010703420004
    790D0506DE5D83467162099377F2ABCFC31FE41211D96835D7D60DF820618DE77
    AD36384A875DA6B0A1DB9BD7B5B8C545422EF9BDD565F5919E445FB5FAF1053
    A382017A30820176
    300E0603551D0F0101FF040403020204
    300F0603551D130101FF040530030101FF
    301D0603551D0E04160414ED5EEC123A2FB60B1C0008027E43CCEFC89DABA5
    301F0603551D23041830168014FB94EE74E1B5701695898E8622289D4C0FE1C31D
    30818D06082B06010505070101048180307E307C06082B060105050730028670
    687474703A2F2F7072697661746563612D636F6E74656E742D
    36393934383961632D303030302D323539302D626234642D
    3838336432346633326630632E73746F726167652E676F6F676C65617069732E636F6D
    2F32346630396135646234376562646364336438632F63612E637274
    3081820603551D1F047B30793077A075A0738671
    687474703A2F2F7072697661746563612D636F6E74656E742D
    36393934383961632D303030302D323539302D626234642D
    3838336432346633326630632E73746F726167652E676F6F676C65617069732E636F6D
    2F32346630396135646234376562646364336438632F63726C2E63726C
    300A06082A8648CE3D0403030369003066023100
    E44AFA33AE391C52FF3178FB141410B0FA20319DFCECC511CC6B5DA5A09354A4DB5D385131FAE59F40AA0FC4B6A835FD
    023100
    C55ECDD65AF396C0EB350CCE785973842F4188F73E6D88FC818580BBC917BB787B0425510E37AB862A4211AF09E85E2C
    """,

    # CERT 3 - Google Droid CA2

    """
    30820264308201EBA003020102021100
    F2C2FE02DFCDD01181E4A3E6B369A28C
    300A06082A8648CE3D040303
    3052311C301A06035504030C134B6579204174746573746174696F6E20434131
    3110300E060355040B0C07416E64726F6964
    31133011060355040A0C0A476F6F676C65204C4C43
    310B3009060355040613025553
    301E170D3236303230393230303131315A
    170D3239303230383230303131315A
    302931133011060355040A130A476F6F676C65204C4C43
    311230100603550403130944726F696420434132
    3076301006072A8648CE3D020106052B8104002203620004
    E4C27E23399C3FCE9C61B019F8DBB0BC5F3EBCE3EDC08EAE73B08CD7C189503C
    689EC8506E37191450549AE18CD939BA933AB808F6215C7D306A3AE3A5C84B48
    BA2A63568C15F5409D74128EE6776A3D3124F037764569F8C8CB544E7C8C3291
    A381AD3081AA
    301F0603551D230418301680145232BB2CFB46439BDCD681A90E6566E03441EA40
    300F0603551D130101FF040530030101FF
    301D0603551D0E04160414FB94EE74E1B5701695898E8622289D4C0FE1C31D
    300E0603551D0F0101FF040403020106
    30470603551D1F0440303E303CA03AA0388636
    68747470733A2F2F616E64726F69642E676F6F676C65617069732E636F6D
    2F6174746573746174696F6E2F6B65795F6361312E63726C
    300A06082A8648CE3D04030303670030640230
    2BC1BECD99254195AB0C74C46363414512E9B46FE494653326BC14F900663393CC460A2D8C8F635975C87165FC475098
    0230
    3B1E6A2033A22C4D212938D2B7E8478BCCBECEE7F6BE1F8048266FEF4A41BA4381DAB4FBDD26CDC00BE2F2ABE21592C4
    """,

    # CERT 4 - Google Key Attestation Root CA

    """
    30820222308201A8A003020102021100
    84A9D0297B0EB58AE7FF0E80DE760605
    300A06082A8648CE3D040303
    3052311C301A06035504030C134B6579204174746573746174696F6E20434131
    3110300E060355040B0C07416E64726F6964
    31133011060355040A0C0A476F6F676C65204C4C43
    310B3009060355040613025553
    301E170D3235303731373232333231385A
    170D3335303731353232333231385A
    3052311C301A06035504030C134B6579204174746573746174696F6E20434131
    3110300E060355040B0C07416E64726F6964
    31133011060355040A0C0A476F6F676C65204C4C43
    310B3009060355040613025553
    3076301006072A8648CE3D020106052B8104002203620004
    23DA23714EDF3E5B050A3C72E8846ACE078EA0AD1BF98B15F453D0CB08B2C3C1
    10453909F6EDEAC1F9C8E031A848B941A829535C97E07C2719BECEB416290D307
    9EEE1F911CCE6DF803914D8A3577B34FDFD143E5EF36C9713C7AC70A8C211AB
    A3423040
    300F0603551D130101FF040530030101FF
    300E0603551D0F0101FF040403020106
    301D0603551D0E041604145232BB2CFB46439BDCD681A90E6566E03441EA40
    300A06082A8648CE3D04030303680030650230
    44DF8CF3BF1F0A91791D824BBA74656A03FCB1ECEA10E2E36DA8A627C71146982F1C06953F522DD8E4569CF4514391E7
    023100
    8A06CB118A447553A6AA46445889B5010E393A7FFACD46731798B91DB387FF34950CAEF6F0050A3E84E005DCFA8B2646
    """
]

expected_fingerprints = [
    "F7C5B9DB207892F7BB9E7DE32296E43351F14E94ED68F08A98D73E68B6BFFFF6",
    "9BBEA5FC3B719476092D2152885FEA15183833D20081598FA843B366C726A5BA",
    "0FFB07DB7A0E30AEC9032736CED813CD1328BE9D318514E5C6126EC764FE310E",
    "187521BE8EEC99791AA793AB339172A67F05B1EC1D1259ADBE6D5FE7D7F5D43B",
    "6D9DB4CE6C5C0B293166D08986E05774A8776CEB525D9E4329520DE12BA4BCC0"
]

nonce = bytes.fromhex(
    "561310C3F8020057B2B5668609A1D5C97F659E28C11886AA5C0761B841DAA5AC"
)

signer = bytes.fromhex(
    "895AE2A241973153BD024A3F5707BED818E7B7BD2A5612646573BBB7D9D93ACA"
)

public_key_der = bytes.fromhex(
    "3059301306072A8648CE3D020106082A8648CE3D03010703420004"
    "8F0462B34D0D67066B9C4BFB7623A958595743C8EFB4D354B1BCB7350B6E5DA8"
    "7BB61F4F25AB03DEF45A8B8339579BD8DC807711AC405331F2622F0C74D2113E"
)

signature = bytes.fromhex(
    "304502207F28211DFA2CE984B5A8DBB740394BE4C8F6E31EF597CCBA1EE57FDBB8DC7524"
    "022100F555A66495034291212BC33CA71207AD4108F4CD990F2CD1E155AB3D264C1521"
)

def check_protected():
    for relative, expected in checkpoints.items():

        actual = hashlib.sha256(
            (root / relative).read_bytes()
        ).hexdigest().upper()

        require(
            actual == expected,
            "Protected: " + relative
        )

def rejected(label, function):
    try:
        function()
    except (ValueError, InvalidSignature) as error:

        require(
            True,
            label + " rejected: " + str(error)
        )
        return

    raise RuntimeError(
        "Unexpected acceptance: " + label
    )

try:

    print()
    print("1. PROTECTED CHECKPOINTS")
    print("=" * 80)

    check_protected()

    path = root / "services" / "terminal_attestation_v1.py"

    spec = importlib.util.spec_from_file_location(
        "wccr_terminal_attestation_runtime_test",
        path
    )

    validator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(validator)

    require(True, "Installed validator imported")

    print()
    print("2. ORIGINAL TCL EVIDENCE INTEGRITY")
    print("=" * 80)

    chain_der = [
        bytes.fromhex("".join(value.split()))
        for value in certificates_hex
    ]

    require(
        len(chain_der) == 5,
        "Five original certificates"
    )

    for index, raw in enumerate(chain_der):

        actual = hashlib.sha256(raw).hexdigest().upper()

        require(
            actual == expected_fingerprints[index],
            "Original certificate SHA256: " + str(index)
        )

    require(
        hashlib.sha256(
            public_key_der
        ).hexdigest().upper() ==
        "4ADA9EF64240AEE303D90D1AEB1584C1EE61354EA9EF808A17056938B21AD672",
        "Original attested public key SHA256"
    )

    chain = validator.decode_chain(chain_der)

    require(
        len(chain) == 5,
        "Complete X509 chain decoded"
    )

    for index, certificate in enumerate(chain):

        print()
        print("CERTIFICATE:", index)
        print("SUBJECT:", certificate.subject.rfc4514_string())
        print("ISSUER:", certificate.issuer.rfc4514_string())
        print("VALID FROM:", certificate.not_valid_before_utc)
        print("VALID UNTIL:", certificate.not_valid_after_utc)

    print()
    print("3. LIVE GOOGLE TRUST VERIFICATION")
    print("=" * 80)

    roots = validator.load_google_roots()
    revoked = validator.load_revocation_status()

    print("APPROVED ROOTS:", len(roots))
    print("REVOCATION ENTRIES:", len(revoked))

    now = datetime.now(timezone.utc)

    print("SERVER UTC:", now.isoformat())

    validator.verify_chain(
        chain,
        roots,
        now=now
    )

    require(
        True,
        "Complete real certificate chain verified"
    )

    validator.check_revocation(
        chain,
        revoked
    )

    require(
        True,
        "All five real certificates pass revocation check"
    )

    print()
    print("4. FULL INSTALLED VALIDATOR")
    print("=" * 80)

    policy = {
        "chain_der": chain_der,
        "public_key_der": public_key_der,
        "nonce": nonce,
        "expected_package":
            "com.wccr.fingerprinttest",
        "expected_signer_sha256": signer,
    }

    result = validator.verify_evidence(**policy)

    require(
        result["attestation_level"] == "tee",
        "Full verification: hardware attestation"
    )

    require(
        result["keymint_level"] == "tee",
        "Full verification: hardware KeyMint"
    )

    require(
        result["verified_boot"] is True,
        "Full verification: Verified Boot"
    )

    require(
        result["device_locked"] is True,
        "Full verification: locked bootloader"
    )

    require(
        result["package_version"] == 11,
        "Full verification: application identity"
    )

    require(
        result["signer_sha256"] == signer.hex().upper(),
        "Full verification: expected test APK signer"
    )

    for key, value in sorted(result.items()):
        print(key.upper() + ":", value)

    print()
    print("5. INDEPENDENT PROOF OF KEY POSSESSION")
    print("=" * 80)

    key = load_der_public_key(public_key_der)

    require(
        isinstance(key, ec.EllipticCurvePublicKey)
        and isinstance(key.curve, ec.SECP256R1),
        "Exact EC P-256 public key"
    )

    leaf_key = chain[0].public_key().public_bytes(
        Encoding.DER,
        PublicFormat.SubjectPublicKeyInfo
    )

    require(
        leaf_key == public_key_der,
        "Leaf certificate bound to original public key"
    )

    key.verify(
        signature,
        nonce,
        ec.ECDSA(hashes.SHA256())
    )

    require(
        True,
        "Independent real ECDSA challenge signature"
    )

    modified_nonce = bytes(
        [nonce[0] ^ 1]
    ) + nonce[1:]

    rejected(
        "Modified challenge signature",
        lambda: key.verify(
            signature,
            modified_nonce,
            ec.ECDSA(hashes.SHA256())
        )
    )

    modified_signature = (
        signature[:-1] +
        bytes([signature[-1] ^ 1])
    )

    rejected(
        "Modified ECDSA signature",
        lambda: key.verify(
            modified_signature,
            nonce,
            ec.ECDSA(hashes.SHA256())
        )
    )

    foreign_key = ec.generate_private_key(
        ec.SECP256R1()
    ).public_key()

    rejected(
        "Foreign public key signature",
        lambda: foreign_key.verify(
            signature,
            nonce,
            ec.ECDSA(hashes.SHA256())
        )
    )

    print()
    print("6. CERTIFICATE CHAIN NEGATIVE TESTS")
    print("=" * 80)

    rejected(
        "Reversed certificate chain",
        lambda: validator.verify_chain(
            list(reversed(chain)),
            roots,
            now=now
        )
    )

    rejected(
        "Missing intermediate certificate",
        lambda: validator.verify_chain(
            [chain[0]] + chain[2:],
            roots,
            now=now
        )
    )

    rejected(
        "Missing root certificate",
        lambda: validator.verify_chain(
            chain[:-1],
            roots,
            now=now
        )
    )

    rejected(
        "Duplicate certificate",
        lambda: validator.decode_chain(
            chain_der + [chain_der[-1]]
        )
    )

    rejected(
        "Unavailable trusted root",
        lambda: validator.verify_chain(
            chain,
            {},
            now=now
        )
    )

    expired_time = (
        min(
            cert.not_valid_after_utc
            for cert in chain
        ) + timedelta(seconds=1)
    )

    rejected(
        "Expired certificate chain",
        lambda: validator.verify_chain(
            chain,
            roots,
            now=expired_time
        )
    )

    premature_time = (
        max(
            cert.not_valid_before_utc
            for cert in chain
        ) - timedelta(seconds=1)
    )

    rejected(
        "Not-yet-valid certificate chain",
        lambda: validator.verify_chain(
            chain,
            roots,
            now=premature_time
        )
    )

    damaged_leaf = (
        chain_der[0][:-1] +
        bytes([chain_der[0][-1] ^ 1])
    )

    damaged_chain = validator.decode_chain(
        [damaged_leaf] + chain_der[1:]
    )

    rejected(
        "Modified certificate signature",
        lambda: validator.verify_chain(
            damaged_chain,
            roots,
            now=now
        )
    )

    for index, certificate in enumerate(chain):

        simulated_revocation = (
            revoked |
            frozenset({certificate.serial_number})
        )

        rejected(
            "Revoked certificate at index " + str(index),
            lambda status=simulated_revocation:
                validator.check_revocation(
                    chain,
                    status
                )
        )

    print()
    print("7. FULL VALIDATOR NEGATIVE TESTS")
    print("=" * 80)

    # Reuse the independently fetched trust material
    # for isolated negative tests only.
    # No production source is changed.

    original_roots_loader = validator.load_google_roots
    original_status_loader = validator.load_revocation_status

    try:

        validator.load_google_roots = lambda: roots
        validator.load_revocation_status = lambda: revoked

        def verify_with(**overrides):

            arguments = dict(policy)
            arguments.update(overrides)

            return validator.verify_evidence(
                **arguments
            )

        foreign_der = foreign_key.public_bytes(
            Encoding.DER,
            PublicFormat.SubjectPublicKeyInfo
        )

        rejected(
            "Full validator: substituted public key",
            lambda: verify_with(
                public_key_der=foreign_der
            )
        )

        rejected(
            "Full validator: wrong nonce",
            lambda: verify_with(
                nonce=modified_nonce
            )
        )

        rejected(
            "Full validator: wrong APK signer",
            lambda: verify_with(
                expected_signer_sha256=b"\x00" * 32
            )
        )

        rejected(
            "Full validator: wrong package",
            lambda: verify_with(
                expected_package="com.fake.terminal"
            )
        )

        rejected(
            "Full validator: tampered certificate",
            lambda: verify_with(
                chain_der=[damaged_leaf] + chain_der[1:]
            )
        )

        validator.load_revocation_status = lambda: (
            revoked |
            frozenset({chain[1].serial_number})
        )

        rejected(
            "Full validator: revoked intermediate",
            lambda: verify_with()
        )

        validator.load_revocation_status = lambda: None

        rejected(
            "Full validator: unavailable revocation data",
            lambda: verify_with()
        )

        validator.load_revocation_status = lambda: revoked
        validator.load_google_roots = lambda: {}

        rejected(
            "Full validator: unavailable trusted root",
            lambda: verify_with()
        )

    finally:

        validator.load_google_roots = original_roots_loader
        validator.load_revocation_status = original_status_loader

    require(
        validator.load_google_roots is original_roots_loader
        and validator.load_revocation_status is original_status_loader,
        "Original live trust functions restored"
    )

    print()
    print("8. FINAL PRODUCTION CHECKPOINTS")
    print("=" * 80)

    check_protected()

    print()
    print("TOTAL PASSED CHECKS:", checks)
    print("FULL REAL CERTIFICATE CHAIN: PASS")
    print("LIVE GOOGLE ROOT VALIDATION: PASS")
    print("LIVE REVOCATION VALIDATION: PASS")
    print("REAL HARDWARE ATTESTATION: PASS")
    print("INDEPENDENT ECDSA SIGNATURE: PASS")
    print("NEGATIVE SECURITY TESTS: PASS")
    print("PRODUCTION APK TRUST: NOT CONFIGURED")
    print("ACTIVATION SERVICE INTEGRATED: NO")
    print("PRODUCTION SOURCE MODIFIED: NO")
    print("DATABASE MODIFIED: NO")
    print("SERVER DEVICE TRUST: DISABLED")
    print("PRODUCTION ACTIVATION: DISABLED")
    print("SERVER RESTART REQUIRED: NO")
    print("RESULT: PASS")

except Exception:

    traceback.print_exc()
    print("TOTAL PASSED CHECKS:", checks)
    print("RESULT: FAIL")
    sys.exit(1)
'@

    $success = $false
    $pushed = $false

    $lines = New-Object 'System.Collections.Generic.List[string]'

    try {

        Push-Location $root
        $pushed = $true

        $previous = $ErrorActionPreference

        try {
            $ErrorActionPreference = "Continue"

            $output = $code | & $python -B - 2>&1
            $exitCode = $LASTEXITCODE
        }
        finally {
            $ErrorActionPreference = $previous
        }

        foreach ($entry in $output) {
            $lines.Add([string]$entry)
        }

        if (
            $exitCode -ne 0 -or
            ($lines -join "`n") -notmatch "(?m)^RESULT: PASS\s*$"
        ) {
            throw "Full certificate chain verification failed"
        }

        $success = $true
    }
    catch {
        $lines.Add("ERROR: " + $_.Exception.Message)
        $lines.Add("RESULT: FAIL")
    }
    finally {

        if ($pushed) {
            Pop-Location
        }

        [System.IO.File]::WriteAllLines(
            $report,
            $lines.ToArray(),
            $utf8
        )
    }

    if ($success) {
        Write-Host "RESULT: PASS" -ForegroundColor Green
    }
    else {
        Write-Host "RESULT: FAIL" -ForegroundColor Red
    }

    Write-Host "REPORT: $report" -ForegroundColor Cyan
}