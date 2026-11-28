from pathlib import Path
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.hazmat.primitives.asymmetric import padding
from cryptography.exceptions import InvalidSignature


def get_padding():
    mgf = padding.MGF1(hashes.SHA256())
    return padding.PSS(mgf=mgf, salt_length=padding.PSS.MAX_LENGTH)


def sign_document(private_key, document):
    signature = private_key.sign(document, get_padding(), hashes.SHA256())
    return signature


def verify_document(public_key, document, signature):
    try:
        public_key.verify(signature, document, get_padding(), hashes.SHA256())
        return True
    except InvalidSignature:
        return False


def write_file(filename, data):
    file = open(Path(__file__).with_name(filename), "wb")
    file.write(data)
    file.close()


def read_file(filename):
    file = open(Path(__file__).with_name(filename), "rb")
    data = file.read()
    file.close()
    return data


def sender():
    print("SENDER")
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    public_key = private_key.public_key()
    print("1. RSA key pair generated (2048 bits)")
    document = b"Pay Rs. 5000 to Rahul Sharma. - Signed by Divyansh"
    write_file("document.txt", document)
    print("2. Document created  :", document.decode())
    signature = sign_document(private_key, document)
    write_file("signature.sig", signature)
    print("3. Document signed with the private key")
    print("   Signature (first 24 bytes, hex):", signature[:24].hex())
    public_key_bytes = public_key.public_bytes(
        serialization.Encoding.PEM,
        serialization.PublicFormat.SubjectPublicKeyInfo,
    )
    write_file("public_key.pem", public_key_bytes)
    print("4. Local transfer simulation - receiver reads: document.txt, signature.sig, public_key.pem")


def receiver():
    print("RECEIVER")
    public_key_bytes = read_file("public_key.pem")
    public_key = serialization.load_pem_public_key(public_key_bytes)
    document = read_file("document.txt")
    signature = read_file("signature.sig")
    print("1. Received document:", document.decode())
    if verify_document(public_key, document, signature):
        print("2. Signature is VALID -> document is authentic and not modified")
    else:
        print("2. Signature is INVALID -> document rejected")


def tampering_test():
    print("ATTACKER CHANGES THE DOCUMENT IN TRANSIT")
    public_key_bytes = read_file("public_key.pem")
    public_key = serialization.load_pem_public_key(public_key_bytes)
    document = read_file("document.txt")
    signature = read_file("signature.sig")
    tampered = document.replace(b"5000", b"50000")
    print("1. Tampered document:", tampered.decode())
    if verify_document(public_key, tampered, signature):
        print("2. Signature is VALID -> document is authentic and not modified")
    else:
        print("2. Signature is INVALID -> document was modified, rejected")


def main():
    sender()
    print()
    receiver()
    print()
    tampering_test()


if __name__ == "__main__":
    main()
