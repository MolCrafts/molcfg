# Sources

A source loads configuration from one origin and returns a plain `dict`. `ConfigLoader` merges multiple sources in order.

## DictSource

Wraps an in-memory dict. Useful for defaults and test fixtures.

```python
from molcfg import DictSource

src = DictSource({"db": {"host": "localhost", "port": 5432}}, name="defaults")
data = src.load()
```

## JsonFileSource

Reads a JSON file from disk.

```python
from molcfg import JsonFileSource

src = JsonFileSource("config.json", name="file")
```

## TomlFileSource

Reads a TOML file from disk.

```python
from molcfg import TomlFileSource

src = TomlFileSource("config.toml", name="file")
```

## YamlFileSource

Reads a YAML file from disk. Requires `pyyaml` (molcfg's single runtime dependency). An empty file loads as `{}`.

```python
from molcfg import YamlFileSource

src = YamlFileSource("config.yaml", name="file")
```

## EnvSource

Reads environment variables and maps them into nested keys by splitting on `_`.

```python
from molcfg import EnvSource

src = EnvSource(
    prefix="APP",
    environ={
        "APP_DB_HOST": "prod-db",
        "APP_DB_PORT": "5432",
        "APP_DEBUG": "true",
    },
)

assert src.load() == {
    "db": {"host": "prod-db", "port": 5432},
    "debug": True,
}
```

`prefix` is stripped and not included in the output key. Keys are lowercased. The split character is configurable via `separator=` (default `"_"`). Pass `environ=` to inject a custom env dict (useful in tests); omit it to read `os.environ`.

## CliSource

Parses a list of `--key=value` or `--key value` arguments.

```python
from molcfg import CliSource

src = CliSource(["--db.host=localhost", "--db.port", "5432", "--debug=true"])
assert src.load() == {"db": {"host": "localhost", "port": 5432}, "debug": True}
```

Dotted keys map directly to nested dicts.

## Coercion

`EnvSource` and `CliSource` coerce string values by default:

| Input | Result |
|-------|--------|
| `"true"` / `"false"` | `bool` |
| `"5432"` | `int` |
| `"3.14"` | `float` |
| `"null"` / `"none"` | `None` |
| `'["a","b"]'` | `list` |
| `'{"x":1}'` | `dict` |

Pass `coerce=False` to keep raw strings.

## Naming sources

All sources accept a `name` argument recorded in metadata:

```python
DictSource({"x": 1}, name="defaults")
EnvSource(prefix="APP", name="env")
```

If you omit `name`, the source records its class name instead (e.g. `"DictSource"`). Use stable, descriptive names. They appear in `Config.meta()` history.

## Declared environment variables

Separately from `EnvSource`, molcfg can read single environment variables that have been declared first. A declaration records what the variable is for and which package reads it, so the variables a program depends on can be listed.

```python
from molcfg import UndeclaredEnvVar, declare_env_var, describe_env, get_env_var

declare_env_var("APP_TOKEN", purpose="Token for the upload service", project="app")

environ = {"APP_TOKEN": "abc123"}
assert get_env_var("APP_TOKEN", environ=environ) == "abc123"
assert get_env_var("APP_TOKEN", default="", environ={}) == ""

assert {
    "name": "APP_TOKEN",
    "purpose": "Token for the upload service",
    "project": "app",
    "set": True,
    "value": "abc123",
} in describe_env(environ)

try:
    get_env_var("APP_UNDECLARED", environ=environ)
except UndeclaredEnvVar:
    pass
```

`get_env_var()` refuses a name that was never declared. `describe_env()` returns one row per declared variable, sorted by name, and `declared_env_vars()` returns the declarations as `EnvVar` objects. Repeating an identical declaration is allowed; declaring the same name with a different purpose or project raises `ValueError`. Pass `environ=` to read a mapping instead of `os.environ`. molcfg itself declares `MOLCRAFTS_HOME` and `HOME`.
