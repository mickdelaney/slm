import marimo

__generated_with = "0.15.0"
app = marimo.App(width="medium")


@app.cell
def _():
    from huggingface_hub import notebook_login
    return (notebook_login,)


@app.cell
def _(notebook_login):
    notebook_login()
    return


if __name__ == "__main__":
    app.run()
