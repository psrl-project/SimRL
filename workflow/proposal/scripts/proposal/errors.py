"""The one error type of proposal rounds, so the command line maps every refusal to one exit code."""


class ProposalError(ValueError):
    """A round cannot do what was asked, with the reason."""
