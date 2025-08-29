from huggingface_hub import notebook_login


def main():
    notebook_login()
    print("Hello from slm!")


if __name__ == "__main__":
    main()
