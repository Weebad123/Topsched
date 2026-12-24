//! The interface contract: the command tree is sound, every line of the
//! parse table is read as it is to be — the exact command, or a usage
//! error — and the parsers of durations and components hold at their
//! edges.

mod support;

use clap::CommandFactory;

use support::table::{table, words, Expected};
use topsched_cli::cli::{self, parse_component, parse_duration, parse_seed, Cli, Millis};
use topsched_cli::{exit_code, CliError};
use topsched_runtime::core::model::health::ComponentRef;
use topsched_runtime::core::model::ids::{
    DomainId, GpuId, LinkId, NicId, NodeId, PlaneId, SwitchId,
};

/// clap's own checks of the tree: no two options of a command share a
/// name or a short flag, every requirement and conflict names an
/// option that is there, every default is a value the option takes.
#[test]
fn the_command_tree_passes_claps_checks() {
    Cli::command().debug_assert();
    // And so does the command with its root help grouped.
    cli::command().debug_assert();
}

/// The measurement the crate is held to: every line of the parse table
/// — sixty and more, valid and invalid — is read as it is to be: the
/// exact command, or a usage error that says what is wrong.
#[test]
fn every_line_of_the_parse_table_is_read_as_it_is_to_be() {
    let rows = table();
    let (mut right, mut valid, mut invalid) = (0, 0, 0);
    for (line, expected) in &rows {
        let parsed = cli::parse(words(line));
        match (expected, parsed) {
            (Expected::Parsed(want), Ok(got)) => {
                assert_eq!(&got, want.as_ref(), "`topsched {line}`");
                valid += 1;
            }
            (Expected::Parsed(_), Err(error)) => {
                panic!(
                    "`topsched {line}` is refused, and is to be read:\n{}",
                    error.render()
                );
            }
            (Expected::Refused(said), Ok(got)) => {
                panic!("`topsched {line}` is read as {got:#?}, and is to be refused ({said})");
            }
            (Expected::Refused(said), Err(error)) => {
                let error = CliError::from(error);
                assert!(
                    matches!(&error, CliError::Usage(_)),
                    "`topsched {line}`: {error:?}"
                );
                assert_eq!(exit_code(&error), 2, "`topsched {line}`");
                let message = error.to_string();
                assert!(
                    message.contains(said),
                    "`topsched {line}`: the message does not say {said:?}:\n{message}"
                );
                invalid += 1;
            }
        }
        right += 1;
    }
    println!(
        "{right} of {} lines read as they are to be: {valid} commands and {invalid} usage errors",
        rows.len()
    );
    assert_eq!(right, rows.len());
    assert!(rows.len() >= 60, "{} lines", rows.len());
    assert!(
        valid >= 30 && invalid >= 30,
        "{valid} valid, {invalid} invalid"
    );
    // Every command of the tree is in the table, read at least once.
    let read: std::collections::BTreeSet<&str> = rows
        .iter()
        .filter_map(|(_, expected)| match expected {
            Expected::Parsed(cli) => Some(cli.command.name()),
            Expected::Refused(_) => None,
        })
        .collect();
    let mut every = Vec::new();
    fn leaves(cmd: &clap::Command, path: String, out: &mut Vec<String>) {
        let subcommands: Vec<&clap::Command> = cmd.get_subcommands().collect();
        if subcommands.is_empty() {
            out.push(path);
            return;
        }
        for sub in subcommands {
            let name = if path.is_empty() {
                sub.get_name().to_owned()
            } else {
                format!("{path} {}", sub.get_name())
            };
            leaves(sub, name, out);
        }
    }
    leaves(&Cli::command(), String::new(), &mut every);
    let missing: Vec<&String> = every
        .iter()
        .filter(|name| !read.contains(name.as_str()))
        .collect();
    assert!(
        missing.is_empty(),
        "commands the table does not read: {missing:?}"
    );
    assert_eq!(every.len(), read.len());
}

/// `-v` counts wherever it is given, at every level of the command.
#[test]
fn verbose_counts_wherever_it_is_given() {
    let count = |line: &str| cli::parse(words(line)).expect(line).global.verbose;
    assert_eq!(count("sim list"), 0);
    assert_eq!(count("-v sim list"), 1);
    assert_eq!(count("-vv sim list"), 2);
    assert_eq!(count("sim list -vvv"), 3);
    assert_eq!(count("-v sim -v list --verbose"), 3);
    assert_eq!(count("--verbose sim list --verbose"), 2);
}

/// A line is read the same with the global options anywhere: before
/// the command, after it, between its words.
#[test]
fn the_global_options_go_anywhere() {
    let lines = [
        "--output json -q sim list --tag smoke",
        "sim --output json list -q --tag smoke",
        "sim list --tag smoke -q --output json",
        "-q sim list --output=json --tag=smoke",
    ];
    let parsed: Vec<Cli> = lines
        .iter()
        .map(|line| cli::parse(words(line)).unwrap_or_else(|e| panic!("{line}: {e}")))
        .collect();
    assert!(
        parsed.windows(2).all(|pair| pair[0] == pair[1]),
        "{parsed:#?}"
    );
}

// ---------------------------------------------------------------------
// Durations
// ---------------------------------------------------------------------

#[test]
fn a_duration_is_a_whole_number_and_a_unit() {
    let read = |text: &str| parse_duration(text);
    // Every unit.
    assert_eq!(read("500ms"), Ok(Millis(500)));
    assert_eq!(read("30s"), Ok(Millis(30_000)));
    assert_eq!(read("10m"), Ok(Millis(600_000)));
    assert_eq!(read("6h"), Ok(Millis(21_600_000)));
    assert_eq!(read("2d"), Ok(Millis(172_800_000)));
    // The edges: nothing, one, leading zeros, the most there is.
    assert_eq!(read("0ms"), Ok(Millis(0)));
    assert_eq!(read("0d"), Ok(Millis(0)));
    assert_eq!(read("1ms"), Ok(Millis(1)));
    assert_eq!(read("007s"), Ok(Millis(7_000)));
    assert_eq!(read("18446744073709551615ms"), Ok(Millis(u64::MAX)));
    assert_eq!(
        read("213503982334d"),
        Ok(Millis(213_503_982_334 * 86_400_000))
    );
    // `m` is minutes, `ms` milliseconds.
    assert_eq!(read("1m"), Ok(Millis(60_000)));
    assert_eq!(read("1ms"), Ok(Millis(1)));
}

#[test]
fn a_duration_that_is_not_one_says_why() {
    let why = |text: &str| parse_duration(text).expect_err(text);
    let cases = [
        ("", "an empty duration"),
        ("30", "has no unit"),
        ("ms", "does not begin with a number"),
        ("5w", "'w' is not a unit of time"),
        ("5sec", "'sec' is not a unit of time"),
        ("5S", "'S' is not a unit of time"),
        ("1.5h", "'.5h' is not a unit of time"),
        ("-5s", "does not begin with a number"),
        ("+5s", "does not begin with a number"),
        (" 5s", "does not begin with a number"),
        ("5 s", "' s' is not a unit of time"),
        ("5s ", "'s ' is not a unit of time"),
        ("1h30m", "'h30m' is not a unit of time"),
        ("18446744073709551616ms", "too long a duration"),
        ("213503982335d", "too long a duration"),
        ("99999999999999999999999d", "too long a duration"),
    ];
    for (text, said) in cases {
        let message = why(text);
        assert!(message.contains(said), "{text:?}: {message}");
        assert!(
            message.contains("500ms") || message.contains("too long"),
            "{text:?}: a hint"
        );
    }
}

// ---------------------------------------------------------------------
// Components
// ---------------------------------------------------------------------

#[test]
fn a_component_is_a_kind_and_a_number() {
    let read = |text: &str| parse_component(text).unwrap_or_else(|e| panic!("{text}: {e}"));
    assert_eq!(read("gpu:12"), ComponentRef::Gpu(GpuId::new(12)));
    assert_eq!(read("link:4"), ComponentRef::Link(LinkId::new(4)));
    assert_eq!(read("node:3"), ComponentRef::Node(NodeId::new(3)));
    assert_eq!(read("plane:1"), ComponentRef::Plane(PlaneId::new(1)));
    assert_eq!(read("domain:7"), ComponentRef::Domain(DomainId::new(7)));
    assert_eq!(read("nic:5"), ComponentRef::Nic(NicId::new(5)));
    assert_eq!(read("switch:2"), ComponentRef::Switch(SwitchId::new(2)));
    // As the scheduler writes them, and back.
    assert_eq!(read("gpu/12"), ComponentRef::Gpu(GpuId::new(12)));
    for component in [
        ComponentRef::Gpu(GpuId::new(0)),
        ComponentRef::Domain(DomainId::new(u32::MAX)),
        ComponentRef::Switch(SwitchId::new(9)),
    ] {
        assert_eq!(read(&component.to_string()), component);
    }
    // The edges of the number.
    assert_eq!(read("gpu:0"), ComponentRef::Gpu(GpuId::new(0)));
    assert_eq!(read("gpu:007"), ComponentRef::Gpu(GpuId::new(7)));
    assert_eq!(
        read("link:4294967295"),
        ComponentRef::Link(LinkId::new(u32::MAX))
    );
}

#[test]
fn a_component_that_is_not_one_says_why() {
    let cases = [
        ("", "is not a component"),
        ("gpu", "is not a component"),
        ("12", "is not a component"),
        ("gpu12", "is not a component"),
        (":12", "'' is not a kind of component"),
        ("disk:1", "'disk' is not a kind of component"),
        ("GPU:1", "'GPU' is not a kind of component"),
        ("rack:1", "'rack' is not a kind of component"),
        ("gpu:", "'' is not the number of a component"),
        ("gpu:x", "'x' is not the number of a component"),
        ("gpu:-1", "'-1' is not the number of a component"),
        ("gpu:+1", "'+1' is not the number of a component"),
        ("gpu: 1", "' 1' is not the number of a component"),
        ("gpu:1.5", "'1.5' is not the number of a component"),
        ("gpu:1:2", "'1:2' is not the number of a component"),
        ("link:4294967296", "'4294967296' is too large a number"),
    ];
    for (text, said) in cases {
        let message = parse_component(text).expect_err(text);
        assert!(message.contains(said), "{text:?}: {message}");
    }
}

#[test]
fn a_seed_is_decimal_or_hexadecimal() {
    assert_eq!(parse_seed("42"), Ok(42));
    assert_eq!(parse_seed("0x2a"), Ok(42));
    assert_eq!(parse_seed("0X0000000000072072"), Ok(0x72072));
    assert_eq!(parse_seed("18446744073709551615"), Ok(u64::MAX));
    assert_eq!(parse_seed("0xffffffffffffffff"), Ok(u64::MAX));
    for bad in [
        "",
        "0x",
        "-1",
        "forty-two",
        "0x1g",
        "18446744073709551616",
        "0x10000000000000000",
    ] {
        assert!(parse_seed(bad).is_err(), "{bad:?}");
    }
}
