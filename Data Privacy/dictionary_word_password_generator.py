from pathlib import Path
import secrets


def load_words(filename):
    words = []
    file = open(filename, "r", encoding="utf-8")
    for line in file:
        word = line.strip()
        if word != "":
            words.append(word)
    file.close()
    return words


def generate_password(words, number_of_words):
    if not words:
        raise ValueError("The dictionary must contain at least one word")
    if number_of_words < 1:
        raise ValueError("Number of words must be positive")
    chosen = []
    for i in range(number_of_words):
        word = secrets.choice(words)
        word = word.capitalize()
        chosen.append(word)
    number = secrets.randbelow(90) + 10
    password = "-".join(chosen)
    password = password + "-" + str(number)
    return password


def main():
    try:
        words = load_words(Path(__file__).with_name("words.txt"))
    except OSError as error:
        print("Cannot read words.txt:", error)
        return
    if not words:
        print("The dictionary is empty.")
        return
    print("Words loaded from dictionary file:", len(words))
    count = int(input("How many words in the password? "))
    if count < 1:
        print("Number of words must be positive.")
        return
    print()
    print("Generated passwords:")
    for i in range(1, 6):
        password = generate_password(words, count)
        print(" ", str(i) + ".", password)


if __name__ == "__main__":
    main()
