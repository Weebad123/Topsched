//! The `topsched` binary: [`topsched_cli::run`] on the process's
//! arguments, environment and terminal, on a runtime of its own; and
//! the exit code it returns.

fn main() {
    let runtime = match tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
    {
        Ok(runtime) => runtime,
        Err(error) => {
            eprintln!("error: the runtime could not be started: {error}");
            std::process::exit(topsched_cli::exit_code(&topsched_cli::CliError::from(
                error,
            )));
        }
    };
    let vars: Vec<(String, String)> = std::env::vars_os()
        .filter_map(|(key, value)| Some((key.into_string().ok()?, value.into_string().ok()?)))
        .collect();
    let mut io = topsched_cli::Io::process();
    let code = runtime.block_on(topsched_cli::run(std::env::args_os(), vars, &mut io));
    drop(runtime);
    std::process::exit(code);
}
