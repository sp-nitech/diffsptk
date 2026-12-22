# Contributing guide

Thank you for your interest in contributing to diffsptk.

## Before submitting a pull request

- Please keep each pull request small and focused on a single topic.
- If you use AI tools, please mention it in the pull request, and carefully review and test the changes yourself before submitting. You should be able to explain every change in your own words.

## Development

The development environment requires [uv](https://docs.astral.sh/uv/).

```sh
make venv    # Set up the environment
make format  # Format the code
make test    # Run the unit tests
```

To test a single module, run `make test MODULE=<module name>`.
