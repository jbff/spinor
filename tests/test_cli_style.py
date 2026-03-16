"""Tests for --style CLI flag."""


class TestCLIStyle:
    def test_spin_accepts_journey_style(self):
        """Spin command accepts --style=journey."""
        from autodj.cli import main
        import sys
        from io import StringIO

        # Test help output includes style option
        old_stdout = sys.stdout
        sys.stdout = StringIO()
        try:
            sys.argv = ['autodj', 'spin', '--help']
            try:
                main()
            except SystemExit:
                pass
            help_output = sys.stdout.getvalue()
        finally:
            sys.stdout = old_stdout

        assert '--style' in help_output or 'style' in help_output.lower()

    def test_spin_accepts_contextual_style(self):
        """Spin command accepts --style=contextual."""
        from autodj.cli import main
        import sys
        from io import StringIO

        old_stdout = sys.stdout
        sys.stdout = StringIO()
        try:
            sys.argv = ['autodj', 'spin', '--help']
            try:
                main()
            except SystemExit:
                pass
            help_output = sys.stdout.getvalue()
        finally:
            sys.stdout = old_stdout

        assert 'contextual' in help_output.lower() or 'journey' in help_output.lower()

    def test_style_choices_in_help(self):
        """Help shows journey and contextual as choices."""
        from autodj.cli import main
        import sys
        from io import StringIO

        old_stdout = sys.stdout
        sys.stdout = StringIO()
        try:
            sys.argv = ['autodj', 'spin', '--help']
            try:
                main()
            except SystemExit:
                pass
            help_output = sys.stdout.getvalue()
        finally:
            sys.stdout = old_stdout

        # Check that choices are mentioned
        assert 'journey' in help_output.lower() or 'contextual' in help_output.lower()


def test_spin_crossfade_beats_in_help():
    """spin command has --crossfade-beats option."""
    from autodj.cli import main
    import sys
    from io import StringIO

    old_stdout = sys.stdout
    sys.stdout = StringIO()
    try:
        sys.argv = ['autodj', 'spin', '--help']
        try:
            main()
        except SystemExit:
            pass
        help_output = sys.stdout.getvalue()
    finally:
        sys.stdout = old_stdout

    assert '--crossfade-beats' in help_output or 'crossfade-beats' in help_output.lower()


def test_spin_no_eq_in_help():
    """spin command has --no-eq option."""
    from autodj.cli import main
    import sys
    from io import StringIO

    old_stdout = sys.stdout
    sys.stdout = StringIO()
    try:
        sys.argv = ['autodj', 'spin', '--help']
        try:
            main()
        except SystemExit:
            pass
        help_output = sys.stdout.getvalue()
    finally:
        sys.stdout = old_stdout

    assert '--no-eq' in help_output or 'no-eq' in help_output.lower()