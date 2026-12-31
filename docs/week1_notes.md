# Week 1 notes

Filled in after running `python src/explore.py`.

## 1. Data facts

- Rows: train 3,218, validation 374, test 404
- Columns: id, subject, body, category, priority, source, template_id
- Missing values: none
- Duplicates: 0 rows with the same subject+body; 2,048 tickets share a subject with another ticket (templates reuse subjects)
- Priority counts (train):
  - Low 725 (22.5%)
  - Medium 1,219 (37.9%)
  - High 927 (28.8%)
  - Critical 347 (10.8%)
- Binary label (train): urgent 1,274 vs not urgent 1,944
- Text length (train): subject median 3 words; body median 32 words
- Source: all train rows are `template`

## 2. Three questions the model must answer

1. Can the model tell urgent tickets (High + Critical) from not urgent tickets
   (Low + Medium) on new tickets it has not seen? Target: good accuracy and
   good F1 for "urgent" on the test split.
2. How many false alarms does it make? When the model says "urgent", how often
   is it right? A wrong urgent call takes support time away from real urgent
   tickets.
3. Does the model still work when urgent words ("urgent", "asap", "priority",
   "critical") are removed from the text? This shows the model learns the
   meaning of the ticket, not only the keywords.

## 3. Label choice

- [x] Binary: urgent (High + Critical) vs not urgent (Low + Medium)
- [ ] Four classes: Low, Medium, High, Critical (stretch goal)

Why did you pick this label?

- The binary label matches a real helpdesk question: "Which tickets need action now?"
- The classes are close to balanced in train (1,274 urgent vs 1,944 not urgent).
  This is easier to learn than the four classes (Critical is only 10.8%).
- Four classes can be a stretch goal after the binary model works.

## 4. Known weakness of the data

The data is synthetic. Write one sentence on why this matters:

- All tickets are synthetic, so the model learns template patterns, not real user
  language. The scores may not hold on real helpdesk tickets. State this on the
  resume and in interviews.

## 5. Label leak check

Does the subject or body contain the label itself? Example: "High priority: ...".
Count how many tickets have this. Write your finding here:

- 487 of 3,218 train tickets (15.1%) contain "priority", "critical", or "urgent"
  in the subject or body.
- Examples: "High priority: ThinkPad X1 Carbon won't boot properly" (High),
  "URGENT: Can't start my laptop" (Critical).
- These words are more common in urgent tickets: Critical 51% (177/347),
  High 29% (269/927), Medium 19% (234/1,219), Low 17% (124/725).
- Risk: the model can cheat by looking for the word "urgent" instead of the
  meaning of the ticket. This is called a label leak.
- Plan for week 2 or 3: remove these words from the text, train again, and
  compare the scores. Report both scores.

## 6. Result for the resume (week 4)

- Test accuracy: ____
- Test F1 for "urgent": ____
- Live link: ____
