# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# This file has been modified from the original NVIDIA Isaac GR00T N1.7.
# Original source: https://github.com/NVIDIA/Isaac-GR00T

from rldx.data.embodiment_tags import EmbodimentTag
from rldx.data.types import ActionConfig, ActionFormat, ActionRepresentation, ActionType, ModalityConfig

MODALITY_CONFIGS = {}


def register_modality_config(config, embodiment_tag=EmbodimentTag.GENERAL_EMBODIMENT):
    if embodiment_tag.value in MODALITY_CONFIGS:
        raise ValueError('Modality schema already registered.')
    MODALITY_CONFIGS[embodiment_tag.value] = config
