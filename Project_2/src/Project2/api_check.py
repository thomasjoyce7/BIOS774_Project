"""Check a file-based OpenAI key with one minimal Responses API request."""
import argparse
import logging
from pathlib import Path
import sys


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--key-file', type=Path, default=Path('~/.config/openai/api_key'),
                        help='File containing only the API key (default: ~/.config/openai/api_key)')
    parser.add_argument('--model', default='gpt-5.6-sol', help='Model to test (default: gpt-5.6-sol)')
    args = parser.parse_args(argv)
    # Never emit SDK/HTTP debug logs or raw exceptions containing request details.
    logging.disable(logging.CRITICAL)
    try:
        key = args.key_file.expanduser().read_text().strip()
    except (OSError, UnicodeError):
        print('FAIL: Cannot read the API key file. Check --key-file and file permissions.', file=sys.stderr)
        return 1
    if not key or any(character.isspace() for character in key):
        print('FAIL: The key file must contain only one nonempty API key.', file=sys.stderr)
        return 1
    try:
        import openai
    except ImportError:
        print('FAIL: Install the SDK with: python -m pip install -r requirements-openai.txt', file=sys.stderr)
        return 1
    try:
        # Pin the official endpoint; do not inherit OPENAI_BASE_URL overrides.
        with openai.OpenAI(api_key=key, base_url='https://api.openai.com/v1',
                           default_headers={'Accept-Encoding': 'identity'},
                           timeout=30.0, max_retries=0) as client:
            response = client.responses.create(
                model=args.model, input='Reply with only OK.',
                max_output_tokens=256, store=False,
                **({'reasoning': {'effort': 'none'}} if args.model == 'gpt-5.6-sol' else {}),
            )
        if response.status != 'completed' or not response.output_text.strip():
            print('FAIL: API accepted the request but did not return a completed text response.', file=sys.stderr)
            return 1
    except openai.AuthenticationError:
        print('FAIL: Authentication rejected (HTTP 401). Check that the key is valid and active.', file=sys.stderr)
        return 1
    except openai.PermissionDeniedError:
        print('FAIL: Access denied (HTTP 403). Check project/key permissions and model access.', file=sys.stderr)
        return 1
    except openai.RateLimitError as error:
        if getattr(error, 'code', None) == 'insufficient_quota':
            message = 'API quota unavailable (HTTP 429). Check project billing and credits.'
        else:
            message = 'API rate/quota limit reached (HTTP 429). Check billing/credits or try later.'
        print('FAIL: ' + message, file=sys.stderr)
        return 1
    except openai.NotFoundError:
        print('FAIL: Model unavailable (HTTP 404). Try --model with a model accessible to your project.', file=sys.stderr)
        return 1
    except openai.APITimeoutError:
        print('FAIL: API request timed out. No retries performed.', file=sys.stderr)
        return 1
    except openai.APIConnectionError:
        print('FAIL: Cannot connect to OpenAI. Check DNS, network access, proxy settings and TLS certificates.', file=sys.stderr)
        return 1
    except openai.APIStatusError as error:
        status = error.status_code if isinstance(error.status_code, int) else 'unknown'
        print(f'FAIL: OpenAI returned HTTP {status}. Check model compatibility and project settings.', file=sys.stderr)
        return 1
    except Exception as error:
        print(f'FAIL: Local SDK/request error ({type(error).__name__}). Check the SDK installation and key-file format.', file=sys.stderr)
        return 1
    print('PASS: API key authenticated and a minimal text-generation request completed.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
