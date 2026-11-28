import hashlib


def hash_password(password):
    password_bytes = password.encode("utf-8")
    sha256_hash = hashlib.sha256(password_bytes)
    hex_string = sha256_hash.hexdigest()
    return hex_string


def main():
    password = input("Enter the password: ")
    hashed = hash_password(password)
    print()
    print("Password    :", password)
    print("SHA-256 hash:", hashed)
    print("Hash length :", len(hashed), "hexadecimal characters (256 bits)")
    # changing one character changes the whole hash
    changed = password[:-1] + ("Y" if password.endswith("X") else "X")
    changed_hash = hash_password(changed)
    print()
    print("Modified password (or X added for empty input):")
    print("Password    :", changed)
    print("SHA-256 hash:", changed_hash)


if __name__ == "__main__":
    main()
