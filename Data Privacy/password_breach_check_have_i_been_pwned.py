from pathlib import Path
import hashlib
import requests

API_URL = "https://api.pwnedpasswords.com/range/"


def pwned_count(password):
    password_bytes = password.encode("utf-8")
    sha1_hash = hashlib.sha1(password_bytes).hexdigest()
    sha1_hash = sha1_hash.upper()
    # only the first 5 characters of the hash are sent to the API
    prefix = sha1_hash[:5]
    suffix = sha1_hash[5:]
    response = requests.get(API_URL + prefix, timeout=10,
                            headers={"Add-Padding": "true"})
    response.raise_for_status()
    lines = response.text.splitlines()
    for line in lines:
        parts = line.split(":")
        hash_suffix = parts[0]
        count = int(parts[1])
        if hash_suffix == suffix:
            return count
    return 0


def check_file(filename):
    with open(filename, "r", encoding="utf-8") as file:
        for number, line in enumerate(file, 1):
            line = line.rstrip("\r\n")
            if not line.strip():
                continue
            if "," not in line:
                print("Line", number, "SKIPPED - expected username,password")
                continue
            username, password = line.split(",", 1)
            name = username.strip().ljust(10)
            try:
                count = pwned_count(password)
            except requests.RequestException as error:
                print(name, "CHECK FAILED -", type(error).__name__)
                continue
            if count > 0:
                print(name, "LEAKED - password found", count, "times in the dataset")
            else:
                print(name, "NOT FOUND - not proof the password is safe")


def main():
    print("Checking passwords in credentials.txt ...")
    print()
    try:
        check_file(Path(__file__).with_name("credentials.txt"))
    except OSError as error:
        print("Cannot read credentials.txt:", error)


if __name__ == "__main__":
    main()
