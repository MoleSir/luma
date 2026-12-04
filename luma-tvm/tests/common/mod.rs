use std::process::Command;

pub fn cc_available() -> bool {
    let cc = std::env::var_os("LUMA_TVM_CC").unwrap_or_else(|| "cc".into());
    Command::new(cc).arg("--version").output().map(|output| output.status.success()).unwrap_or(false)
}

#[macro_export]
macro_rules! require_cc {
    () => {
        if !$crate::common::cc_available() {
            if std::env::var_os("LUMA_TVM_REQUIRE_CC").is_some() {
                panic!("LUMA_TVM_REQUIRE_CC is set but no C compiler is available");
            }
            eprintln!("skipping: no C compiler available");
            return;
        }
    };
}
