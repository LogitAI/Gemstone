# The fixed beginning of a prompt on disk (design, agent proposal, not confirmed)

Nothing of this is built. It writes something made from a prompt's text to disk, so the owner decides first. The questions for
the owner are at the end.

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
| first answer after a start | about 70 s less of the 97 (estimate: 8,704 tokens, 17 whole parts of 512) |
| file, E4B, float32 | about 0.33 GB (calculated) |
| writing | once for each new beginning: a new version of the client, or another set of tools |
| reading the file | not measured |

Sliding-window layers need only their last 511 tokens there. With every position of theirs it would be about 1 GB.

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
- At most 1 GB in all (`GEMSTONE_PROMPT_DISK`, 0 turns it off and deletes what is there). The longest unused go first. Nothing is written when
  less than 10 GB would stay free on that disk.
- Unused for 30 days: deleted at the next start.
- Deleted with the model.
- Off on phones, where the session keeps its own cache and storage is short.
- In the settings: a switch, the size in use, and a button that deletes it.

The numbers 1 GB, 10 GB and 30 days are guesses to start from.

## Before it is built

1. The verdict on E4B read whole against in parts (running). This design stands on parts.
2. #381, which keeps the beginning in memory also on a first start.
3. Measured on the real model: the size of the file, the time to write and to read it, and the first answer with it.

## Questions for the owner

1. May Gemstone write this at all?
2. On or off when nothing is set? Proposal: on for a server that only this computer can reach, off for one open to the network.
3. Is a file nobody used for 30 days to be deleted?
