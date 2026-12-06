fn main() {
    // The same widget style on every platform (and it follows the system's dark mode).
    let config = slint_build::CompilerConfiguration::new().with_style("fluent".into());
    slint_build::compile_with_config("ui/app.slint", config).expect("cannot compile the UI");

    // The icon and description Windows shows for the program file.
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows") {
        println!("cargo:rerun-if-changed=packaging/windows/icon.ico");
        winresource::WindowsResource::new()
            .set_icon("packaging/windows/icon.ico")
            .set("ProductName", "VelvetVoice")
            .set("FileDescription", "VelvetVoice text to speech")
            .compile()
            .expect("cannot embed the Windows icon");
    }
}
