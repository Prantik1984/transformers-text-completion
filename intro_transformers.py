from transformers import pipeline, AutoTokenizer

def complete_text(prompt):
    generator = pipeline(
        "text-generation",
        model="distilgpt2",
    )

    outputs = generator(
        prompt,
        max_new_tokens=80,  # how many tokens to generate
        do_sample=True,  # enable sampling (more creative)
        temperature=0.9,  # creativity
    )
    return outputs[0]["generated_text"]


if __name__ == "__main__":
    prompt=input("Enter something creative : ")
    print(complete_text(prompt))
