# The fixed beginning of a prompt on disk

It writes something made from a prompt's text to disk, so the owner decided first (2027-01-02, at the end). What the code does is
in SPEC S1.12 (`api/src/main/prompt_disk.py`).

## Why

A harness sends the same instructions and the same tools with every talk. With Claude Code 2.1.357 and Gemma 4 E4B, counted
on one recorded request:

| | tokens |
|---|---|
| the whole first request | 11,692 |
| its fixed beginning: system prompt and tools | 8,938 |
| the same after another question, or from another folder | 8,938 |

In memory the beginning is kept already (SPEC S1.12), but only until the server stops or the model is unloaded. After that the first
answer waits for all 11,692 tokens again: 97 s on a Mac mini M1 (120 tokens/s).

## What it would save, and its price

| | |
|---|---|
| file, E4B, float32 | 645 MB for 5,632 tokens, so about 1 GB for Claude Code's 8,704 (calculated) |
| writing | 0.9 to 1.0 s, once for each new beginning: a new version of the client, or another set of tools |
| reading | 0.5 to 0.7 s |
| first text of the first answer after a start | 5.3 and 5.1 s instead of 45.7 s, the same answer |

Measured on a Mac mini M1 on 2027-01-02, 4 threads, torchnative 0.1.0b13, before the compiled graphs were there, one run without the file and
two with it. (A second run without it took 82 s beside other work and does not count.)

Every position of a sliding-window layer is written too, as the tree in memory has it, so a talk that goes on from the file is like
one that goes on in memory. (The last 511 tokens would be enough there and a third of the size, but such nodes could not be branched from.)

## What is written

- **Only what comes before the talk.** The prompt is made twice with two different first questions. What both begin with is the
  system prompt and the tools; whole parts of that are kept. The question, the history, the folder's name and the date, which Claude Code puts
  into its first message, come later and are never written.
- **Keys and values, not text.** The file holds no text and no tokens. That is not encryption: with the model, somebody could
  work out much of the text from them. So it is treated like the text itself.
- **Only for a beginning seen in two talks with different first questions**, under the same API key, while the server runs. One-off
  prompts are never written. The count stays in memory.
- A system prompt can hold private things: another client may put a name or notes there. The rule above does not prevent that,
  which is why there is a switch.

## How it is found again

The file's name is a SHA-256 over: the tokens, the API key's hash, the model's file (id, revision, size), the dtype and the quantisation, the size of a
part, and the versions of torchnative, transformers and this format. If any of them differs, the file is simply not found. Another API key
never finds it, also not by the time an answer takes.

The answer has to be the same bit for bit as without the file. That is a test, with the real model too. A file that is damaged or
does not fit is deleted, and the prompt is read as today.

## Limits

- `$HF_HOME/gemstone/prompts/<model>`, beside the kept graphs. Folder and files readable by the user only (0700 and 0600; on
  Windows the user's own profile).
- At most 2 GB in all (`GEMSTONE_PROMPT_DISK`, 0 turns it off and deletes what is there). The longest unused go first. Nothing is written when
  less than 10 GB would stay free on that disk.
- Unused for 30 days: deleted at the next start.
- Deleted with the model.
- Off on phones, where the session keeps its own cache and storage is short.
- In the settings: a switch, the size in use, and a button that deletes it.

The numbers 2 GB and 10 GB are guesses to start from. One beginning of this size takes about 1 GB with E4B.

## Decided by the owner (2027-01-02)

1. Gemstone may write this.
2. On for a server that only this computer can reach; off for one open to the network and on phones.
3. A file nobody used for 30 days is deleted.
4. Only the fixed beginning, the instructions and the tools, never what the user typed; files readable by the user only; a switch to turn it
   off and a way to delete the files.
