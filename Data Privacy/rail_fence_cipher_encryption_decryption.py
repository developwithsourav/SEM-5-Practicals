def rail_pattern(length, rails):
    if rails < 1:
        raise ValueError("Number of rails must be positive")
    if rails == 1:
        return [0] * length
    # rail number for every character position (zig-zag)
    pattern = []
    rail = 0
    step = 1
    for i in range(length):
        pattern.append(rail)
        if rail == 0:
            step = 1
        elif rail == rails - 1:
            step = -1
        rail = rail + step
    return pattern


def rail_fence_encrypt(plaintext, rails):
    if rails < 2:
        return plaintext
    pattern = rail_pattern(len(plaintext), rails)
    ciphertext = ""
    for r in range(rails):
        for i in range(len(plaintext)):
            if pattern[i] == r:
                ciphertext = ciphertext + plaintext[i]
    return ciphertext


def rail_fence_decrypt(ciphertext, rails):
    if rails < 2:
        return ciphertext
    pattern = rail_pattern(len(ciphertext), rails)
    plaintext = [""] * len(ciphertext)
    k = 0
    for r in range(rails):
        for i in range(len(ciphertext)):
            if pattern[i] == r:
                plaintext[i] = ciphertext[k]
                k = k + 1
    return "".join(plaintext)


def show_rails(text, rails):
    pattern = rail_pattern(len(text), rails)
    for r in range(rails):
        row = ""
        for i in range(len(text)):
            if pattern[i] == r:
                row = row + text[i]
            else:
                row = row + "."
        print(" Rail", r + 1, ":", row)


def main():
    plaintext = input("Enter the plaintext: ")
    rails = int(input("Enter the number of rails: "))
    if rails < 1:
        print("Number of rails must be positive.")
        return
    print()
    print("Zig-zag arrangement:")
    show_rails(plaintext, rails)
    encrypted = rail_fence_encrypt(plaintext, rails)
    decrypted = rail_fence_decrypt(encrypted, rails)
    print()
    print("Plaintext       :", plaintext)
    print("Number of rails :", rails)
    print("Encrypted text  :", encrypted)
    print("Decrypted text  :", decrypted)


if __name__ == "__main__":
    main()
