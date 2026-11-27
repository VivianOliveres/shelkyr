# Decision log

This directory records **why** the project is the way it is, and above all what was
**rejected**, so the same option is not proposed again every few weeks.

- One file per topic (`storage-layout.md`, `model-selection.md`, `data-privacy.md`), not a
  journal. A new decision on a topic is appended to that topic's file.
- One `## ` heading per entry, starting with the date and stating the decision. Headings
  are the index: `grep -n '^## ' .claude/decisions/*.md`.
- Entries are permanent. A reversed decision gets a new dated entry naming the one it
  supersedes.
- A number in an entry is a dated fact: read the current value from the code.
- Granting an exception (personal data, a branch, a destructive operation, a paid run) is
  the owner's decision; the entry records who granted it.

```markdown
## <YYYY-MM-DD>: <the decision, as a statement>

**Problem**: what forced a choice, concretely enough for a reader a year from now.
**Decided**: what was chosen, precisely enough to act on (modules, datasets, flags).
**Rejected**: each alternative considered and why it lost. This is the part nobody can
reconstruct from the code.
**Open** (optional): what is deliberately left undecided, and whose call it is.
```
