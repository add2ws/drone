//! UTF-8 safe multiline input buffer with cursor movement and prompt history.

use ratatui::text::Span;

#[derive(Debug, Default)]
pub struct InputBuffer {
    text: String,
    /// Byte index into `text`; always guaranteed to sit on a UTF-8 char boundary.
    cursor: usize,
    history: Vec<String>,
    /// `None` when editing fresh input, `Some(idx)` when browsing `history[idx]`.
    history_pos: Option<usize>,
    /// Draft saved when entering history browsing.
    saved_draft: String,
}

impl InputBuffer {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn as_str(&self) -> &str {
        &self.text
    }

    pub fn is_empty(&self) -> bool {
        self.text.is_empty()
    }

    pub fn is_multiline(&self) -> bool {
        self.text.contains('\n')
    }

    pub fn line_count(&self) -> usize {
        self.text.split('\n').count().max(1)
    }

    pub fn set_text(&mut self, value: impl Into<String>) {
        self.text = value.into();
        self.cursor = self.text.len();
        self.history_pos = None;
    }

    pub fn clear(&mut self) {
        self.text.clear();
        self.cursor = 0;
        self.history_pos = None;
        self.saved_draft.clear();
    }

    pub fn insert_char(&mut self, c: char) {
        self.text.insert(self.cursor, c);
        self.cursor += c.len_utf8();
        self.history_pos = None;
    }

    pub fn insert_newline(&mut self) {
        self.insert_char('\n');
    }

    pub fn backspace(&mut self) {
        if self.cursor == 0 {
            return;
        }
        let prev = self.prev_char_boundary(self.cursor);
        self.text.drain(prev..self.cursor);
        self.cursor = prev;
        self.history_pos = None;
    }

    pub fn delete(&mut self) {
        if self.cursor >= self.text.len() {
            return;
        }
        let next = self.next_char_boundary(self.cursor);
        self.text.drain(self.cursor..next);
        self.history_pos = None;
    }

    pub fn move_left(&mut self) {
        if self.cursor > 0 {
            self.cursor = self.prev_char_boundary(self.cursor);
        }
    }

    pub fn move_right(&mut self) {
        if self.cursor < self.text.len() {
            self.cursor = self.next_char_boundary(self.cursor);
        }
    }

    pub fn move_home(&mut self) {
        let line_start = self.text[..self.cursor]
            .rfind('\n')
            .map(|idx| idx + 1)
            .unwrap_or(0);
        self.cursor = line_start;
    }

    pub fn move_end(&mut self) {
        let line_end = self.text[self.cursor..]
            .find('\n')
            .map(|rel| self.cursor + rel)
            .unwrap_or(self.text.len());
        self.cursor = line_end;
    }

    pub fn delete_to_start(&mut self) {
        let line_start = self.text[..self.cursor]
            .rfind('\n')
            .map(|idx| idx + 1)
            .unwrap_or(0);
        if line_start < self.cursor {
            self.text.drain(line_start..self.cursor);
            self.cursor = line_start;
            self.history_pos = None;
        }
    }

    pub fn delete_to_end(&mut self) {
        let line_end = self.text[self.cursor..]
            .find('\n')
            .map(|rel| self.cursor + rel)
            .unwrap_or(self.text.len());
        if self.cursor < line_end {
            self.text.drain(self.cursor..line_end);
            self.history_pos = None;
        }
    }

    pub fn delete_prev_word(&mut self) {
        if self.cursor == 0 {
            return;
        }
        let mut pos = self.cursor;
        while pos > 0 {
            let prev = self.prev_char_boundary(pos);
            let ch = self.text[prev..pos].chars().next().unwrap_or(' ');
            if ch.is_whitespace() {
                pos = prev;
            } else {
                break;
            }
        }
        while pos > 0 {
            let prev = self.prev_char_boundary(pos);
            let ch = self.text[prev..pos].chars().next().unwrap_or(' ');
            if !ch.is_whitespace() {
                pos = prev;
            } else {
                break;
            }
        }
        self.text.drain(pos..self.cursor);
        self.cursor = pos;
        self.history_pos = None;
    }

    pub fn push_history(&mut self, entry: String) {
        let trimmed = entry.trim();
        if trimmed.is_empty() {
            return;
        }
        if self.history.last().is_some_and(|last| last == trimmed) {
            return;
        }
        self.history.push(trimmed.to_owned());
        if self.history.len() > 100 {
            self.history.remove(0);
        }
    }

    pub fn history_prev(&mut self) {
        if self.history.is_empty() {
            return;
        }
        let next_idx = match self.history_pos {
            None => {
                self.saved_draft = self.text.clone();
                self.history.len() - 1
            }
            Some(0) => 0,
            Some(i) => i - 1,
        };
        self.history_pos = Some(next_idx);
        self.text = self.history[next_idx].clone();
        self.cursor = self.text.len();
    }

    pub fn history_next(&mut self) {
        let Some(curr) = self.history_pos else {
            return;
        };
        if curr + 1 < self.history.len() {
            let next_idx = curr + 1;
            self.history_pos = Some(next_idx);
            self.text = self.history[next_idx].clone();
        } else {
            self.history_pos = None;
            self.text = std::mem::take(&mut self.saved_draft);
        }
        self.cursor = self.text.len();
    }

    /// Return `(row, col_display_width)` of the cursor for terminal cursor placement.
    pub fn cursor_visual_pos(&self) -> (usize, usize) {
        let before = &self.text[..self.cursor];
        let mut row = 0usize;
        let mut last_line = before;
        for (i, ch) in before.char_indices() {
            if ch == '\n' {
                row += 1;
                last_line = &before[i + 1..];
            }
        }
        let col = Span::raw(last_line).width();
        (row, col)
    }

    fn prev_char_boundary(&self, idx: usize) -> usize {
        let mut p = idx.saturating_sub(1);
        while p > 0 && !self.text.is_char_boundary(p) {
            p -= 1;
        }
        p
    }

    fn next_char_boundary(&self, idx: usize) -> usize {
        let mut p = idx + 1;
        while p < self.text.len() && !self.text.is_char_boundary(p) {
            p += 1;
        }
        p.min(self.text.len())
    }
}
