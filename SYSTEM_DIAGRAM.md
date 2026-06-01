# System Diagram

This document describes the current prompt flow and component interactions in [`main.py`](/Users/nandan/hippocratic/AI%20Agent%20Deployment%20Engineer%20Takehome/main.py).

```mermaid
flowchart LR
    U[User] --> |Request / Feedback| SC[Safety Checker]
    SC --> |Appropriate Request| ST[Storyteller]
    SC --> |Inappropriate Request| U
    ST --> |Generated Story| J[Judge]
    J -->|Revision Notes| ST
    J -->|Approved Story| U
```

## Prompt Flow

1. The `User` provides an initial request or revision feedback.
2. The `Safety Checker` blocks inappropriate inputs before story generation.
3. The `Storyteller` generates or revises the story using the session context.
4. The `Judge` scores the draft and either:
   - sends revision notes back to the `Storyteller`, or
   - returns an approved story to the `User`
5. The loop repeats until the user inputs "Exit".
