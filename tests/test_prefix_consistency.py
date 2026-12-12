"""Compare token-prefix consistency across Qwen3.5 chat templates."""

from pathlib import Path
from transformers import AutoTokenizer

MODEL = "mlx-community/Qwen3.5-9B-MLX-4bit"
REVISION = "938d8919941c6e7efd3c7150eff7fe9d12afa631"
ROOT = Path(__file__).resolve().parents[1]
TEMPLATES = ROOT / "templates"

MESSAGES = [
    {
        "role": "system",
        "content": "You are a concise technical assistant.",
    },
    {
        "role": "user",
        "content": "Explain the purpose of OSPF in three sentences.",
    },
]

EXTENDED = MESSAGES + [
    {
        "role": "assistant",
        "content": (
            "OSPF (Open Shortest Path First) is a link-state routing "
            "protocol used to dynamically exchange routing information "
            "within a single autonomous system. It calculates the most "
            "efficient path to network destinations by using the "
            "Shortest Path First algorithm based on link costs. "
            "This ensures fast convergence and loop-free routing "
            "in complex, scalable network environments."
        ),
    },
    {
        "role": "user",
        "content": "How does OSPF differ from BGP?",
    },
]


def tokenize(tokenizer, messages, template):
    rendered = tokenizer.apply_chat_template(
        messages,
        chat_template=template,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )

    return tokenizer.encode(
        rendered,
        add_special_tokens=False,
    )


def common_prefix(first, second):
    count = 0

    for a, b in zip(first, second):
        if a != b:
            break
        count += 1

    return count


def main():
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL,
        revision=REVISION,
    )

    for filename in (
        "original_chat_template.jinja",
        "experimental_chat_template.jinja",
    ):
        template = (TEMPLATES / filename).read_text()

        original = tokenize(tokenizer, MESSAGES, template)
        extended = tokenize(tokenizer, EXTENDED, template)
        prefix = common_prefix(original, extended)

        print(f"\n--- {filename} ---")
        print(f"Original tokens: {len(original)}")
        print(f"Extended tokens: {len(extended)}")
        print(f"Common prefix:   {prefix}")
        print(f"Prefix match:    {prefix / len(original):.2%}")

        if prefix < len(original):
            print(f"First divergence: token index {prefix}")
            print("Original divergent tokens:")

            for token in original[prefix:prefix + 8]:
                print(token, repr(tokenizer.decode([token])))

            print("Extended divergent tokens:")

            for token in extended[prefix:prefix + 8]:
                print(token, repr(tokenizer.decode([token])))


if __name__ == "__main__":
    main()
