# molcfg

[![CI](https://img.shields.io/github/actions/workflow/status/MolCrafts/molcfg/test.yml?label=CI)](https://github.com/MolCrafts/molcfg/actions/workflows/test.yml)
[![PyPI](https://img.shields.io/pypi/v/molcrafts-molcfg?label=PyPI)](https://pypi.org/project/molcrafts-molcfg/)
[![License](https://img.shields.io/badge/license-BSD--3--Clause-blue)](LICENSE)

molcfg is a configuration library for Python programs. It loads settings from
dictionaries, JSON, TOML and YAML files, environment variables and command-line
arguments, merges them in priority order into one `Config` object, validates
the result against a class-based schema, and records which source set each
value. It is written in Python, is used as an imported library, and has one
runtime dependency, PyYAML.

The settings of a program usually arrive from several places at once: built-in
defaults, one or more files, the environment and the command line. After they
are merged, the origin of a value is lost, and a setting that exists only in
the environment of one shell cannot be reported by any command, so two
processes started differently disagree without notice. molcfg is built as the
shared configuration layer of the MolCrafts packages and is meant to keep
that information: every value can be traced to the source that set it and to
the sources it overrode, a merge returns a copy and leaves its inputs
unchanged, and an environment variable is read only after it has been declared
with its purpose, so the variables a program depends on can always be listed.

## Installing molcfg

molcfg is published on PyPI as `molcrafts-molcfg` and imported as `molcfg`. It
requires Python 3.12 or later and PyYAML 6.0 or later.

```bash
pip install molcrafts-molcfg
```

## Building from source

```bash
git clone https://github.com/MolCrafts/molcfg.git
cd molcfg
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
ruff check .
pytest -q
```

The manual is built with `pip install -e ".[docs]"` followed by
`zensical build --strict`.

## Example

Sources are listed from lowest to highest priority and merged by a
`ConfigLoader`. The resulting `Config` is read by attribute or by dotted path,
`meta()` reports where a value came from, and `validate()` checks the merged
data against a schema written as annotated classes:

```python
from molcfg import CliSource, ConfigLoader, DictSource, EnvSource, Range, validate


class Database:
    host: str
    port: int
    __constraints__ = {"port": [Range(1, 65535)]}


class Settings:
    db: Database


cfg = ConfigLoader([
    DictSource({"db": {"host": "localhost", "port": 5432}}, name="defaults"),
    EnvSource(prefix="APP", name="env"),
    CliSource(["--db.port=6432"], name="cli"),
]).load()

validate(cfg.to_dict(), Settings)

assert cfg.db.port == 6432
assert cfg.meta("db.port") == {"source": "cli", "history": ("defaults", "cli")}
```

## Capabilities

- Sources
  - `DictSource`: in-memory mappings
  - `JsonFileSource`, `TomlFileSource`, `YamlFileSource`: files, which may be
    marked optional
  - `EnvSource`: environment variables selected by prefix and nested by a
    separator
  - `CliSource`: `--key=value` and `--key value` arguments with dotted keys
  - `Source`: the base class for further sources
- Merging
  - Strategies: `DEEP_MERGE`, `OVERRIDE`, `APPEND`
  - `ConfigLoader`: an ordered list of sources in which later sources win
  - `ProfileLoader`: named profile overlays on a common base
- `Config` container
  - Attribute and dotted-path access
  - Freezing, and snapshots with rollback
  - Change callbacks
  - Source tracking: `meta()` gives the last source and the history of sources
    for a key
  - Reading and writing JSON, TOML and YAML
- Validation
  - Schemas: annotated classes, nested schemas, defaults, rejection of
    undeclared fields
  - Types: unions, `Literal`, `list[T]`, `dict[K, V]`, optional fields
  - Constraints: `Range`, `OneOf`, `Pattern`, `Length`
  - Errors: every violation is collected into one `ValidationError`
- Object construction
  - `Registry`: maps a string key, or a mapping with a `type` key, to a class
    or factory
  - `Build`: resolves an annotated field through a registry during validation
- Interpolation
  - `${path.to.key}` references to other keys
  - `${env:VAR}` references to environment variables
  - Detection of circular references
- Concurrency
  - `ThreadSafeConfig`: a wrapper that serializes access through a re-entrant
    lock
  - `FileLock`: an exclusive file lock on POSIX and Windows
- Environment and paths
  - Declared environment variables: `declare_env_var`, `get_env_var`,
    `describe_env`
  - `project_config_dir`: the per-project directory
    `~/.molcrafts/<name>/config/`, relocated by `MOLCRAFTS_HOME`

## Documentation

- [The manual](https://docs.molcrafts.org/molcfg/) is the entry point.
- [Getting started](https://docs.molcrafts.org/molcfg/getting-started/): the
  `Config` container, layered loading, source tracking and serialization
- [Sources](https://docs.molcrafts.org/molcfg/sources/): how each source parses
  its input
- [Validation](https://docs.molcrafts.org/molcfg/validation/): schemas,
  defaults, strict mode and constraints
- [Merge](https://docs.molcrafts.org/molcfg/merge/): strategies, `ConfigLoader`
  and `ProfileLoader`
- [Registry](https://docs.molcrafts.org/molcfg/registry/): construction of
  objects from configuration values
- [Concurrency](https://docs.molcrafts.org/molcfg/concurrency/): the
  thread-safe wrapper, file locks and interpolation
- [API reference](https://docs.molcrafts.org/molcfg/api/): the exported
  interface, module by module
- [Issue tracker](https://github.com/MolCrafts/molcfg/issues)

## Directory organization

- [`src/molcfg`](src/molcfg): The package, one module per concern: `config`,
  `source`, `merge`, `validation`, `registry`, `concurrency`, `environment`,
  `paths` and `errors`
- [`tests`](tests): Unit tests of each module and integration tests of layered
  loading and source tracking
- [`docs`](docs): Sources of the manual

## Contributing

Contributions are welcome. [CONTRIBUTING.md](CONTRIBUTING.md) describes the
setup, the local checks, the continuous-integration jobs and what a pull
request is expected to contain.

## License

molcfg is distributed under the [BSD 3-Clause License](LICENSE).
