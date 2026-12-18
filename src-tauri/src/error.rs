use serde::{Serialize, Serializer};

/// Error type returned by Tauri commands. Any `anyhow`-compatible error converts into it,
/// and it serializes as a plain string for the frontend.
#[derive(Debug)]
pub struct CmdError(String);

impl<E: Into<anyhow::Error>> From<E> for CmdError {
    fn from(e: E) -> Self {
        CmdError(format!("{:#}", e.into()))
    }
}

impl Serialize for CmdError {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(&self.0)
    }
}

pub type CmdResult<T> = Result<T, CmdError>;
