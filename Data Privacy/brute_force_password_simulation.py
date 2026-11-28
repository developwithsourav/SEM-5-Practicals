import itertools
import string
import time

CHARACTERS = string.ascii_lowercase + string.digits


def brute_force(target, max_length):
    # returns the number of attempts, or 0 if the password is not found
    attempts = 0
    for length in range(1, max_length + 1):
        for combination in itertools.product(CHARACTERS, repeat=length):
            attempts = attempts + 1
            guess = "".join(combination)
            if guess == target:
                return attempts
    return 0


def main():
    target = input("Enter the password to attack (a-z, 0-9 only): ")
    max_length = int(input("Maximum length the attacker will try: "))
    if not target or any(ch not in CHARACTERS for ch in target):
        print("Use a nonempty demo password containing a-z and 0-9 only.")
        return
    if max_length < 1:
        print("Maximum length must be positive.")
        return
    print()
    print("Character set size :", len(CHARACTERS))
    print("Starting brute-force attack ...")
    start = time.perf_counter()
    attempts = brute_force(target, max_length)
    end = time.perf_counter()
    time_taken = round(end - start, 3)
    print()
    if attempts > 0:
        print("Password cracked  :", target)
        print("Attempts made     :", attempts)
    else:
        print("Password not found within the given length")
    print("Time taken        :", time_taken, "seconds")
    print()
    print("Total possible combinations for each length:")
    for length in range(1, 9):
        total = len(CHARACTERS) ** length
        print("  Length", length, ":", total)


if __name__ == "__main__":
    main()
