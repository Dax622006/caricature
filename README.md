# Caricature

**A slider that turns up your texting style.**

Give a small local AI a few messages written the way you talk. Ask it anything, then drag the slider to make its answer sound more (or much too much) like that.

No training. Everything runs on your own computer.

![The same question at strength 0, 1.5 and 2](demo.gif)

## Real output

Question: *How can I make a cake?* These are the opening words of each answer.

| Strength | Answer starts with |
| --- | --- |
| 0 | Well, first you need to gather your ingredients. |
| 1.5 | wait what?? make a cake? man, that's like asking how to build a spaceship! |
| 2 | wait wait wait, man! are you asking how to make a cake |

It does not always go well. At strength 2, the model also wandered off into "how can i make a cat?" before getting to the recipe.

## How it works

The model reads your messages twice: once told to copy their tone, once told to ignore it. For every next word, Caricature compares the two and pushes further in the direction of your tone:

    score = styled + strength * (styled - plain)

## Run it

You need Python 3.11 or newer. An NVIDIA graphics card is recommended. It was developed on an RTX 3050 6GB laptop.

1. Download this project: click the green **Code** button, then **Download ZIP**, and extract it. Open a terminal in that folder.

2. Install:

       pip install -r requirements.txt

   On Windows with an NVIDIA card, install the graphics card version of PyTorch too:

       pip uninstall torch -y
       pip install torch --index-url https://download.pytorch.org/whl/cu132

3. Copy `my_sentences.example.txt` to `my_sentences.txt` and put your own messages in it, one per line.

4. Start it:

       python caricature_web.py

Your browser opens at http://127.0.0.1:8000. Press Ctrl+C in the terminal to stop.

The first start downloads the model (Qwen2.5-1.5B-Instruct, about 3 GB).

## Strength

| Value | What to expect |
| --- | --- |
| 0 | Imitates your messages, no boost |
| 1.5 | A good starting point |
| 2 | Louder and more casual |
| 3 | Often falls apart |

## Limits

- It picks up a few favourite words and an attitude, not your whole personality.
- Answers come from a small model and can be wrong.
- The swear word filter is basic. Read answers before sharing them.

## Credit

The idea of amplifying the difference between two sets of predictions is not new. See research on logit difference amplification, context-aware decoding and classifier-free guidance. Caricature is a small, playful tool built on that idea.
