# BachaParhao AI · App flow

A parent turns a school question into a short teaching activity. The parent checks what the app read before the lesson begins.

## 1. Parent journey

```mermaid
flowchart TD
    A[Home] --> B[Teach my child]
    A --> S[Prepared example]
    B --> C[Upload photo or use camera]
    B --> E[Type a question]
    C --> D[Groq Vision reads the page]
    D --> F[Parent reviews and corrects text]
    E --> F
    F --> G[Choose grade, language and objects]
    G --> H[Generate teaching plan]
    H --> I[Listen and try an activity]
    S --> I
    I --> J{Understood?}
    J -->|Yes| K[Practice together]
    J -->|Partly| L[Try a new example]
    J -->|Still confused| M[Teach prerequisites]
    M --> H
    L --> H
    K --> N[Feedback and session progress]
```

## 2. Voice questions and optional retrieval

```mermaid
flowchart TD
    A[Record question] --> B[Groq Whisper]
    B --> C[Edit transcript]
    D[Type question] --> C
    E[Extra textbook photos] --> F[Read and confirm pages]
    F --> G[Session reference text]
    G --> H[TF-IDF passage retrieval]
    C --> H
    H --> I[Groq with lesson and recent chat]
    I --> J[Short answer and retrieved excerpts]
    J --> K[Read on screen]
    J --> L[Optional Urdu or English speech]
```

Retrieval applies to follow-up questions when extra pages are attached. It ranks overlapping character patterns. Questions in a different script can miss relevant text. A retrieved passage is a candidate source, not proof that an answer is correct. The main lesson uses the confirmed question directly.

## 3. Homework check

```mermaid
flowchart TD
    A[Original question] --> C[Review both fields]
    B[Child answer] --> C
    C --> D{Simple numeric operation?}
    D -->|Yes| E[Python fraction check]
    D -->|No| F[Groq feedback]
    E --> F
    F --> G[Strength, correction, hint and practice]
```

## 4. What gets shared

| Action | Where it goes |
| --- | --- |
| Upload | Streamlit server memory. Crop names and faces before uploading. |
| Read page | Resized image sent to Groq when requested. |
| Generate or check | Confirmed text and applicable context sent to Groq. |
| Transcribe | Recording sent to Groq Whisper. |
| Listen | Speech text sent to Google through gTTS. Translation can also call Groq. |
| Clear my data | Clears app session content. It cannot undo earlier requests to providers. |

## 5. Three-minute pitch

**0–30 seconds** · Ask how a parent who struggles with English could help with fractions. Open the Urdu interface.

**30–90 seconds** · Photograph “What is one fourth of 12?” and check the extracted numbers. Enter twelve pencils as available objects. Generate a lesson and listen to one step.

**90–135 seconds** · Arrange four groups of three. Choose Still confused to demonstrate a second teaching strategy. Ask a spoken follow-up and correct the transcript if necessary.

**135–180 seconds** · Generate three questions, choose answers and show actual session progress. End by explaining the privacy controls. If the network fails, use Home → Try demo → Yes · practice → Start sample and disclose that the example is prepared.
