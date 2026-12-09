import argparse
import mimetypes

import base64
from openai.types.chat import ChatCompletionMessageParam
from llm.openrouter import openrouter

def main() -> None:
    parser = argparse.ArgumentParser(description="A direct CLI tool without subcommands.")


    parser.add_argument("--image", type=str, help="Path to image file that is to be described")
    parser.add_argument("--query", type=str, help="Search query")
    
    args = parser.parse_args()

    if args.image is None and args.query is None:
        parser.print_help()
        return

    mime, _ = mimetypes.guess_type(args.image)
    mime = mime or "image/jpeg"
    system_prompt = """
    Given the included image and text query, rewrite the text query to improve search results from a movie database. Make sure to:
    - Synthesize visual and textual information
    - Focus on movie-specific details (actors, scenes, style, etc.)
    - Return only the rewritten query, without any additional commentary
    """
    
    with open(args.image, 'rb') as file:
        data_url = f"data:{mime};base64,{base64.b64encode(file.read()).decode()}"
        messages: list[ChatCompletionMessageParam] = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": system_prompt.strip()},
                    {"type": "image_url", "image_url": {"url": data_url}},
                    {"type": "text", "text": args.query.strip()},
                ],
            }
        ]

        op = openrouter()
        response = op.trigger_prompt(messages)
        if response is None:
            return
        
        content = response.choices[0].message.content
        if content is None:
            raise RuntimeError("No text in API response")

        print(f"Rewritten query: {content.strip()}")
        if response.usage is not None:
            print(f"Total tokens:    {response.usage.total_tokens}")

if __name__ == "__main__":
    main()