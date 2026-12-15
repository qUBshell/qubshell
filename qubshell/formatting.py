# Copyright 2026 qUBshell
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

"""Implementation of helper methods and constants to format outputs."""

# TRANSLATION TABLES:

# Subscript translation table
SUB = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")

# Superscript translation table
SUP = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")


# Unicode Fraction slash U+2044 / Breaks monospace
SMALL_SLASH = '⁄'