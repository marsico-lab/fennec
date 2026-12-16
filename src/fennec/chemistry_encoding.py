"""Versioned terminal chemistry features for newly trained Fennec models.

terminal_v2 appends explicit 5'-phosphate and vinyl-phosphate features to the
legacy 27 channels. VP retains its reviewed vinyl-phosphonate meaning. These
source-defined chemical categories are distinct; no structural alias is inferred.

terminal_v3 keeps those 29 channels bit-identical and appends eleven flag channels
for source-defined chemistry the legacy one-hot blocks cannot express: 2'-O-
methoxyethyl, 2'-F-4'-thio, 4'-O-methylene phosphonate, cyclopropyl phosphonate,
3'-3' reverse linkages, 2-aminoadenine, pseudouridine, (L)-alpha-threofuranosyl,
the Hyp-(GalNAc-alkyl)3 linker, and locked or unlocked ribose on a 2'-O-methyl
residue. That last pair needs flags because the legacy sugar-modification block is
a single one-hot: a residue can be 2'-O-methyl there or locked, never both. Plain
LNA/UNA on unsubstituted ribose keeps using that block ('+A', '-A') unchanged.

Each flag co-occurs with the body bits of the residue it qualifies instead of being
one-hot against the others, so a terminal_v2 matrix is a strict prefix of its
terminal_v3 counterpart and terminal_v2 weights transfer by zero-padding the input
convolution. No structural alias is inferred here either: a flag means the source
named that chemistry, never a near neighbour.
"""
import numpy as np
from .featurizer import BACKBONE_MOD_MAPPING, helm_one_hot_encode, helm_one_hot_decode

SCHEMAS = ('legacy', 'terminal_v2', 'terminal_v3')
SCHEMA_WIDTHS = {'legacy': 27, 'terminal_v2': 29, 'terminal_v3': 40}
TERMINAL_CHANNELS = {'P5': 27, 'VPO': 28}
EXTENSION_CHANNELS = {'moe': 29, 'thio4f': 30, 'mphos': 31, 'cprop': 32, 'inverted': 33,
                      'amino2': 34, 'pseudoU': 35, 'tna': 36, 'L961': 37,
                      'lna': 38, 'una': 39}
# 5'-terminal groups share the single terminal slot with P5/VPO (row 0 only).
V3_TERMINAL_TOKENS = {'MP': 'mphos', 'CP': 'cprop'}
TERMINAL_SLOT_CHANNELS = (TERMINAL_CHANNELS['P5'], TERMINAL_CHANNELS['VPO'],
                          EXTENSION_CHANNELS['mphos'], EXTENSION_CHANNELS['cprop'])
# A linker that trails the residue it follows, like L96, but with no legacy channel.
V3_TRAILING_TOKENS = {'L961': 'L961'}
_EXTENSION_BASES = ('A', 'C', 'G', 'U', 'T')
# 2'-O-methyl residues, which the legacy one-hot writes in lower case. Keeping these
# separate from _EXTENSION_BASES is what stops 'aeo' (2'-O-methyl AND methoxyethyl,
# two mutually exclusive 2' substituents) from parsing as a valid token.
_EXTENSION_2OME_BASES = ('a', 'c', 'g', 'u', 't')
# (suffix, flag, extra body suffix, stems the suffix may qualify)
_EXTENSION_SUFFIXES = (('f4t', 'thio4f', 'f', _EXTENSION_BASES),
                       ('eo', 'moe', '', _EXTENSION_BASES),
                       ('tn', 'tna', '', _EXTENSION_BASES),
                       ('ln', 'lna', '', _EXTENSION_2OME_BASES),
                       ('un', 'una', '', _EXTENSION_2OME_BASES))
_2OME_LOCK_SUFFIXES = {'lna': 'ln', 'una': 'un'}
_CONFLICTING_5P = {'VP', 'P', 'p', 's', '2p', 'L96', 'L10'}


def resolve_chemistry_schema(data, requested=None):
    declared = set()
    if 'chemistry_schema' in data:
        if data.chemistry_schema.isna().any():
            raise ValueError('Every row must declare chemistry_schema when that column is present')
        declared = set(data.chemistry_schema)
        if len(declared) != 1:
            raise ValueError('Mixed chemistry schemas; explicitly migrate the dataset to one schema')
    schema = requested or (next(iter(declared)) if declared else 'legacy')
    if schema not in SCHEMAS:
        raise ValueError(f'Unknown chemistry schema: {schema}')
    if declared and declared != {schema}:
        raise ValueError(f'Dataset chemistry schema {declared} differs from requested {schema}')
    return schema


def split_extension_token(token):
    """Fennec token -> (body token, terminal_v3 flag), or (token, None) when plain.

    The body token is what the legacy 27 channels encode; the flag carries the part
    they cannot express. Returns (None, flag) for tokens that occupy no body row.
    """
    if token in V3_TERMINAL_TOKENS:
        return None, V3_TERMINAL_TOKENS[token]
    if token in V3_TRAILING_TOKENS:
        return None, V3_TRAILING_TOKENS[token]
    if token.startswith('^') and len(token) > 1:
        return token[1:], 'inverted'
    if token in ('a2n', 'A2n'):
        return token[0], 'amino2'
    if token == 'psu':
        return 'U', 'pseudoU'
    for suffix, flag, body_suffix, stems in _EXTENSION_SUFFIXES:
        if token.endswith(suffix) and len(token) > len(suffix):
            stem = token[:-len(suffix)]
            if stem in stems:
                return stem + body_suffix, flag
    return token, None


def join_extension_token(body_token, flag):
    """Inverse of :func:`split_extension_token` for one (body, flag) pair."""
    if flag == 'inverted':
        return '^' + body_token
    if flag == 'amino2':
        return body_token + '2n'
    if flag == 'pseudoU':
        return 'psu'
    if flag == 'thio4f':
        if not body_token.endswith('f'):
            raise ValueError('thio4f requires a 2-prime-fluoro body residue')
        return body_token[:-1] + 'f4t'
    if flag == 'moe':
        return body_token + 'eo'
    if flag == 'tna':
        return body_token + 'tn'
    if flag in _2OME_LOCK_SUFFIXES:
        if body_token not in _EXTENSION_2OME_BASES:
            raise ValueError(f'{flag} qualifies a 2-prime-O-methyl residue, not {body_token}')
        return body_token + _2OME_LOCK_SUFFIXES[flag]
    raise ValueError(f'Flag {flag} does not qualify a residue')


def _extension_tokens(tokens):
    """Tokens that only terminal_v3 can represent."""
    return [t for t in tokens if split_extension_token(t) != (t, None)]


def _body_rows(body):
    """Row index per body token, replicating helm_one_hot_encode's row assignment.

    A backbone token after the first position is absorbed into the preceding
    residue and owns no row (``None``); a synthetic leading phosphate takes row 0.
    """
    rows, nuc = [], 0 if body[0] in BACKBONE_MOD_MAPPING else 1
    for index, component in enumerate(body):
        if index > 0 and component in BACKBONE_MOD_MAPPING:
            rows.append(None)
        else:
            rows.append(nuc)
            nuc += 1
    return rows


def _lower_v3(tokens):
    """terminal_v3 tokens -> (terminal token, body tokens, [(row, flag)])."""
    slot = [i for i, t in enumerate(tokens) if t in TERMINAL_CHANNELS or t in V3_TERMINAL_TOKENS]
    if slot and slot != [0]:
        raise ValueError('A terminal modification must occur exactly once at the 5-prime end')
    terminal = tokens[0] if slot else None
    rest = tokens[1:] if slot else list(tokens)
    if not rest:
        raise ValueError('Missing nucleotides or conflicting 5-prime terminal chemistry')
    body, pending = [], []
    for token in rest:
        body_token, flag = split_extension_token(token)
        if body_token is None:
            if not body:
                raise ValueError(f'{token} must follow the residue it qualifies')
            pending.append((len(body) - 1, flag))
            continue
        if flag is not None:
            pending.append((len(body), flag))
        body.append(body_token)
    if not body:
        raise ValueError('Missing nucleotides or conflicting 5-prime terminal chemistry')
    rows = _body_rows(body)
    flags = []
    for index, flag in pending:
        if rows[index] is None:
            raise ValueError('A terminal_v3 flag cannot qualify a bare backbone token')
        flags.append((rows[index], flag))
    if len({row for row, _ in flags}) != len(flags):
        raise ValueError('At most one terminal_v3 residue flag per position')
    return terminal, body, flags


def encode_chemistry(seq, schema='legacy', sequence_length=25):
    if schema not in SCHEMAS:
        raise ValueError(f'Unknown chemistry schema: {schema}')
    tokens = str(seq).split()
    if not tokens:
        raise ValueError('Empty chemistry sequence')
    special = [i for i, t in enumerate(tokens) if t in TERMINAL_CHANNELS]
    if schema == 'legacy':
        if special:
            raise ValueError('P5/VPO require terminal_v2 encoding and newly trained weights')
        if _extension_tokens(tokens):
            raise ValueError('Extended chemistry requires terminal_v3 encoding and newly trained weights')
        return helm_one_hot_encode(seq, one_hot_seq_len=sequence_length)
    if schema == 'terminal_v2' and _extension_tokens(tokens):
        raise ValueError('Extended chemistry requires terminal_v3 encoding and newly trained weights')
    flags = []
    if schema == 'terminal_v3':
        terminal, body_tokens, flags = _lower_v3(tokens)
    else:
        if special and special != [0]:
            raise ValueError('A terminal modification must occur exactly once at the 5-prime end')
        terminal = tokens.pop(0) if special else None
        body_tokens = tokens
    if not body_tokens or terminal and body_tokens[0] in _CONFLICTING_5P:
        raise ValueError('Missing nucleotides or conflicting 5-prime terminal chemistry')
    body = ' '.join(body_tokens)
    old = np.asarray(helm_one_hot_encode(body, one_hot_seq_len=sequence_length), dtype=np.int8)
    if not old[1:, :8].any():
        raise ValueError('A strand must contain nucleotides')
    # Legacy encoding can skip unknown tokens, truncate or collapse explicit P.
    # None of those is allowed in the new, canonical schema.
    if helm_one_hot_decode(old) != body:
        raise ValueError('Chemistry cannot be encoded losslessly; unknown/noncanonical token or truncation')
    result = np.zeros((sequence_length, SCHEMA_WIDTHS[schema]), dtype=np.int8)
    result[:, :27] = old
    if terminal:
        channel = TERMINAL_CHANNELS.get(terminal) or EXTENSION_CHANNELS[V3_TERMINAL_TOKENS[terminal]]
        result[0, channel] = 1
    for row, flag in flags:
        if row >= sequence_length:
            raise ValueError('Chemistry cannot be encoded losslessly; unknown/noncanonical token or truncation')
        result[row, EXTENSION_CHANNELS[flag]] = 1
    return result.tolist()


def decode_chemistry(matrix, schema='legacy'):
    if schema not in SCHEMAS:
        raise ValueError(f'Unknown chemistry schema: {schema}')
    data = np.asarray(matrix)
    width = SCHEMA_WIDTHS[schema]
    if data.ndim != 2 or data.shape[1] != width or data.shape[0] < 1:
        raise ValueError(f'{schema} expects a nonempty positions-by-{width} matrix')
    if schema == 'legacy':
        return helm_one_hot_decode(data)
    if not np.isin(data, [0, 1]).all() or data[1:, 27:29].any() or data[0, 27:29].sum() > 1:
        raise ValueError('Invalid terminal chemistry channels')
    if schema == 'terminal_v2':
        prefix = next((token + ' ' for token, index in TERMINAL_CHANNELS.items() if data[0, index]), '')
        result = prefix + helm_one_hot_decode(data[:, :27])
    else:
        slot = [c for c in TERMINAL_SLOT_CHANNELS if data[0, c]]
        if len(slot) > 1 or data[1:, list(TERMINAL_SLOT_CHANNELS)].any():
            raise ValueError('Invalid terminal chemistry channels')
        names = {**{v: k for k, v in TERMINAL_CHANNELS.items()},
                 **{EXTENSION_CHANNELS[f]: t for t, f in V3_TERMINAL_TOKENS.items()}}
        prefix = names[slot[0]] + ' ' if slot else ''
        result = prefix + _decode_v3_body(data)
    if not np.array_equal(np.asarray(encode_chemistry(result, schema, sequence_length=len(data))), data):
        raise ValueError('Noncanonical or contradictory chemistry matrix')
    return result


def _decode_v3_body(data):
    """Re-attach terminal_v3 residue flags to the decoded 27-channel body."""
    body = helm_one_hot_decode(data[:, :27])
    tokens = body.split()
    if not tokens:
        return body
    residue_flags = {EXTENSION_CHANNELS[f]: f for f in
                     ('moe', 'thio4f', 'inverted', 'amino2', 'pseudoU', 'tna', 'L961',
                      'lna', 'una')}
    out = []
    for token, row in zip(tokens, _body_rows(tokens)):
        out.append(token)
        if row is None:
            continue
        present = [flag for channel, flag in residue_flags.items() if data[row, channel]]
        if len(present) > 1:
            raise ValueError('At most one terminal_v3 residue flag per position')
        if not present:
            continue
        flag = present[0]
        if flag in V3_TRAILING_TOKENS.values():
            out.append(next(t for t, f in V3_TRAILING_TOKENS.items() if f == flag))
        else:
            out[-1] = join_extension_token(token, flag)
    unused = [row for row in range(len(data)) for channel in residue_flags
              if data[row, channel] and row not in [r for r in _body_rows(tokens) if r is not None]]
    if unused:
        raise ValueError('Invalid terminal chemistry channels')
    return ' '.join(out)
