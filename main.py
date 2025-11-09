# main.py
import argparse
from ocr_backend import ocr_pdf, pages_to_text

def main():
    p = argparse.ArgumentParser()
    p.add_argument("pdf", help="path to pdf")
    p.add_argument("--out", "-o", help="output .txt file", default=None)
    args = p.parse_args()

    pages = ocr_pdf(args.pdf)
    text = pages_to_text(pages)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text)
        print("Saved to", args.out)
    else:
        print(text)

if __name__ == "__main__":
    main()
