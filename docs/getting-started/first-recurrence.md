# First Recurrence

## Completion-relative task

Add a task whose next link is due twelve days after completion:

```bash
task add "Mow the lawn" cp:12d
```

Complete it normally:

```bash
task <id> done
```

Nautical creates the next pending task in the same chain. The new task has a
new UUID and incremented `link`, while `chainID`, recurrence configuration,
and supported carry fields remain consistent.

Use `cp:12d` for twelve days after completion. For a schedule that advances
from the current due or scheduled date, use a
[fixed interval](../guides/completion-periods.md#fixed-schedule-from-the-current-target)
such as `cp:'fix(12d)'`.

## Calendar task

Add a weekly review anchored to Monday at 09:00:

```bash
task add "Weekly review" anchor:"w:mon@t=09:00"
```

Nautical previews the first due date and upcoming matches before Taskwarrior
saves the root task. Complete the task normally to advance the chain.

Use `anchor` when the important question is: **which calendar dates and times
should contain this task?**

## Multiple times in one day

```bash
task add "Drink water" anchor:"w:mon..sun@t=09,12,18"
```

Bare hours and `HH:MM` values can be mixed. Every time is a separate occurrence
in the same recurrence stream.

## Choose missed-occurrence behavior

`anchor_mode` controls what happens when one or more calendar matches are
already in the past:

```bash
task add "Practice" anchor:"w:mon..fri@t=09,17" anchor_mode:skip
task add "Submit records" anchor:"m:1@t=09:00" anchor_mode:all
```

- `skip` jumps to the next future match.
- `all` creates every missed match in order.
- `flex` skips backlog once, then changes itself to `all`.

## Optional short UDA aliases

If descriptions are your preferred interactive input surface, enable the
opt-in aliases in `config-nautical.toml`:

```toml
enable_uda_aliases = true
```

Then the recurrence fields can be written as a trailing description block:

```bash
task add "Weekday review a:w:mon..fri@t=09 am:skip"
task 42 modify "a:w:mon,wed,fri@t=09 am:flex"
```

The available aliases are `a:` (`anchor`), `af:` (`anchor_file`), `am:`
(`anchor_mode`), `o:` (`omit`), `of:` (`omit_file`), `cm:` (`chainMax`), and
`cu:` (`chainUntil`). The value starts immediately after the colon, so write
`a:w:mon`, not `a: w:mon`. Aliases are intended for interactive commands;
scripts should use canonical UDA arguments. See the complete [UDA reference](../reference/udas.md)
for clearing fields and modify-time conflict rules.

## Inspect the result

```bash
nautical navigator --explain "w:mon..fri@t=09,17"
nautical query occurrences --uuid TASK_UUID --count 5
```

Continue with [Completion periods](../guides/completion-periods.md) or
[Calendar anchors](../guides/calendar-anchors.md).
