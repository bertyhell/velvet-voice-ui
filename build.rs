fn main() {
    // The same widget style on every platform (and it follows the system's dark mode).
    let config = slint_build::CompilerConfiguration::new().with_style("fluent".into());
    slint_build::compile_with_config("ui/app.slint", config).expect("cannot compile the UI");
}
