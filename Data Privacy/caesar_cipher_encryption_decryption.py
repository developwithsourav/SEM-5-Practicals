def caesar_encrypt(plaintext, shift):
    ciphertext = ""
    for ch in plaintext:
        if "A" <= ch <= "Z":
            position = ord(ch) - ord("A")
            new_position = (position + shift) % 26
            ciphertext = ciphertext + chr(new_position + ord("A"))
        elif "a" <= ch <= "z":
            position = ord(ch) - ord("a")
            new_position = (position + shift) % 26
            ciphertext = ciphertext + chr(new_position + ord("a"))
        else:
            ciphertext = ciphertext + ch
    return ciphertext


def caesar_decrypt(ciphertext, shift):
    return caesar_encrypt(ciphertext, -shift)


def main():
    plaintext = input("Enter the plaintext: ")
    shift = int(input("Enter the shift (key): "))
    encrypted = caesar_encrypt(plaintext, shift)
    decrypted = caesar_decrypt(encrypted, shift)
    print()
    print("Plaintext      :", plaintext)
    print("Shift (key)    :", shift)
    print("Encrypted text :", encrypted)
    print("Decrypted text :", decrypted)


if __name__ == "__main__":
    main()
