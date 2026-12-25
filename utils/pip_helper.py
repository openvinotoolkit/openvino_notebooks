import sys


def pip_install(*args):
    import subprocess  # nosec - disable B404:import-subprocess check

    cli_args = []
    preserve_next_arg = False

    for arg in args:
        if preserve_next_arg:
            cli_args.append(str(arg))
            preserve_next_arg = False
        else:
            cli_args.extend(str(arg).split())
            if arg in ("-r", "--requirement"):
                preserve_next_arg = True
    subprocess.run([sys.executable, "-m", "pip", "install", *cli_args], check=True)  # nosec B603 - pip install via sys.executable
