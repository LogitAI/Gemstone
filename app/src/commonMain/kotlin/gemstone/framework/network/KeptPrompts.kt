package gemstone.framework.network

import kotlinx.serialization.json.Json
import kotlinx.serialization.json.boolean
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import kotlinx.serialization.json.long


/**
 * The fixed beginnings of prompts a server keeps on its disk (SPEC S1.12): whether it does, whether it can ([available]: not
 * on one that is open to the network), and how much there is.
 */
data class KeptPrompts(val on: Boolean, val available: Boolean, val bytes: Long) {
    companion object {
        /** Parses the answer of `/api/prompts`. Throws on invalid JSON. */
        fun parse(text: String): KeptPrompts {
            val fields = Json.parseToJsonElement(text).jsonObject
            return KeptPrompts(
                fields.getValue("on").jsonPrimitive.boolean,
                fields.getValue("available").jsonPrimitive.boolean,
                fields.getValue("bytes").jsonPrimitive.long
            )
        }
    }
}
