const button = document.querySelector('#copy');
if (button) {
  button.hidden = false;
  button.addEventListener('click', async () => {
    const entry = document.querySelector('#entry');
    const status = document.querySelector('#copy-status');
    try {
      await navigator.clipboard.writeText(entry.textContent);
      status.textContent = 'Copied.';
    } catch {
      const range = document.createRange();
      range.selectNodeContents(entry);
      const selection = window.getSelection();
      selection.removeAllRanges();
      selection.addRange(range);
      status.textContent = 'BibTeX selected. Use the copy shortcut.';
    }
  });
}
