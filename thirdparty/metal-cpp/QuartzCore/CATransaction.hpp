//-------------------------------------------------------------------------------------------------------------------------------------------------------------
//
// QuartzCore/CATransaction.hpp
//
// Copyright 2020-2024 Apple Inc.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
//-------------------------------------------------------------------------------------------------------------------------------------------------------------

#pragma once

//-------------------------------------------------------------------------------------------------------------------------------------------------------------

#include "../Foundation/NSObject.hpp"

#include "CADefines.hpp"
#include "CAPrivate.hpp"

//-------------------------------------------------------------------------------------------------------------------------------------------------------------

namespace CA
{

class Transaction : public NS::Referencing<Transaction>
{
public:
    static void begin();
    static void commit();
};

} // namespace CA

//-------------------------------------------------------------------------------------------------------------------------------------------------------------

_CA_INLINE void CA::Transaction::begin()
{
    Object::sendMessage<void>(_CA_PRIVATE_CLS(CATransaction), _CA_PRIVATE_SEL(begin));
}

//-------------------------------------------------------------------------------------------------------------------------------------------------------------

_CA_INLINE void CA::Transaction::commit()
{
    Object::sendMessage<void>(_CA_PRIVATE_CLS(CATransaction), _CA_PRIVATE_SEL(commit));
}

//-------------------------------------------------------------------------------------------------------------------------------------------------------------
