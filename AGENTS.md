# Code Review Rules

- Check that reading a memory respects the existing visibility and letter rules in both the dashboard and its attachment routes.
- Keep raw Markdown intact when changing display formatting. Check round trips for existing records, including records without optional metadata.
- Use temporary storage and synthetic fixtures for tests. Do not include real vault contents or service credentials in fixtures, logs or PRs.
- For changes to shipped runtime files, check the update manifest against the committed bytes. Flag changes to storage formats or deletion behavior that lack migration and recovery notes.
