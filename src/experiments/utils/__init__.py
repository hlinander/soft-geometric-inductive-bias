from __future__ import annotations

"""
Utility submodule for Kinetix feature selection and PGA multivector helpers.
This package re-exports the public surface that training code expects.
"""

from .feature_select import (
    FeatureUse,
    BlockUse,
    FeaturePlan,
    build_feature_plan,
    make_flat_selector,
)
from .mv_projector import (
    MV_SIZE,
    default_basis,
    validate_basis,
    SpatialKind,
    DualVariant,
    VelConst,
    AngVelMode,
    KinetixConfig,
    EmbeddedEntities,
    embed_kinetix_entities_to_pga,
    extract_kinetix_entities_from_pga,
    make_kinetix_tools,
    make_kinetix_tools_batched,
    get_kinetix_flat_functions,
    _counts_circle,
    _counts_polygon,
    _counts_joint,
    _counts_thruster,
    KinSpec,
)
from .mv_tokens import (
    EntityTokenLayout,
    build_entity_token_layout,
    entity_tokens_from_flat,
    entity_tokens_to_flat,
)

__all__ = [
    # feature selection
    'FeatureUse',
    'BlockUse',
    'FeaturePlan',
    'build_feature_plan',
    'make_flat_selector',
    # projector config
    'MV_SIZE',
    'default_basis',
    'validate_basis',
    'SpatialKind',
    'DualVariant',
    'VelConst',
    'AngVelMode',
    'KinetixConfig',
    # encode/decode helpers
    'EmbeddedEntities',
    'embed_kinetix_entities_to_pga',
    'extract_kinetix_entities_from_pga',
    'make_kinetix_tools',
    'make_kinetix_tools_batched',
    'get_kinetix_flat_functions',
    'KinSpec',
    '_counts_circle',
    '_counts_polygon',
    '_counts_joint',
    '_counts_thruster',
    # token utilities
    'EntityTokenLayout',
    'build_entity_token_layout',
    'entity_tokens_from_flat',
    'entity_tokens_to_flat',
]
