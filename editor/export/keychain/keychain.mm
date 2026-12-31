/**************************************************************************/
/*  keychain.mm                                                           */
/**************************************************************************/
/*                         This file is part of:                          */
/*                             GODOT ENGINE                               */
/*                        https://godotengine.org                         */
/**************************************************************************/
/* Copyright (c) 2014-present Godot Engine contributors (see AUTHORS.md). */
/* Copyright (c) 2007-2014 Juan Linietsky, Ariel Manzur.                  */
/*                                                                        */
/* Permission is hereby granted, free of charge, to any person obtaining  */
/* a copy of this software and associated documentation files (the        */
/* "Software"), to deal in the Software without restriction, including    */
/* without limitation the rights to use, copy, modify, merge, publish,    */
/* distribute, sublicense, and/or sell copies of the Software, and to     */
/* permit persons to whom the Software is furnished to do so, subject to  */
/* the following conditions:                                              */
/*                                                                        */
/* The above copyright notice and this permission notice shall be         */
/* included in all copies or substantial portions of the Software.        */
/*                                                                        */
/* THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,        */
/* EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF     */
/* MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. */
/* IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY   */
/* CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,   */
/* TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE      */
/* SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.                 */
/**************************************************************************/

#include "keychain.h"

#import <AppKit/AppKit.h>
#import <Foundation/Foundation.h>

HashMap<String, String> get_code_signing_identities() {
	HashMap<String, String> out;

	static uint8_t codesign_oid[8] = { 0x2b, 0x06, 0x01, 0x05, 0x05, 0x07, 0x03, 0x03 }; // id-kp-codeSigning
	CFDataRef codesign_oid_data = CFDataCreateWithBytesNoCopy(nullptr, codesign_oid, sizeof(codesign_oid), kCFAllocatorNull);

	CFDictionaryRef query = (__bridge CFDictionaryRef) @{ (__bridge id)kSecClass : (__bridge id)kSecClassCertificate, (__bridge id)kSecMatchLimit : (__bridge id)kSecMatchLimitAll };
	CFTypeRef match;
	if (SecItemCopyMatching((CFDictionaryRef)query, &match) == noErr) {
		CFArrayRef identities = (CFArrayRef)match;
		for (CFIndex i = 0; i < CFArrayGetCount(identities); i++) {
			SecCertificateRef certificate = (SecCertificateRef)CFArrayGetValueAtIndex(identities, i);
			if (!certificate) {
				continue;
			}
			CFArrayRef keys = (__bridge CFArrayRef) @[ (__bridge id)kSecOIDX509V1SubjectName, (__bridge id)kSecOIDExtendedKeyUsage ];
			CFDictionaryRef values = SecCertificateCopyValues(certificate, keys, nullptr);
			if (values) {
				bool is_cs = false;
				{
					CFDictionaryRef dict = (CFDictionaryRef)CFDictionaryGetValue(values, kSecOIDExtendedKeyUsage);
					if (dict) {
						CFArrayRef array = (CFArrayRef)CFDictionaryGetValue(dict, kSecPropertyKeyValue);
						if (array) {
							for (CFIndex j = 0; j < CFArrayGetCount(array); j++) {
								CFDataRef usage = (CFDataRef)CFArrayGetValueAtIndex(array, j);
								if (CFEqual(usage, codesign_oid_data)) {
									is_cs = true;
									break;
								}
							}
						}
					}
				}
				if (!is_cs) {
					CFRelease(values);
					continue;
				}
				CFStringRef name = SecCertificateCopySubjectSummary(certificate);
				if (name) {
					CFDictionaryRef dict = (CFDictionaryRef)CFDictionaryGetValue(values, kSecOIDX509V1SubjectName);
					if (dict) {
						CFArrayRef array = (CFArrayRef)CFDictionaryGetValue(dict, kSecPropertyKeyValue);
						if (array) {
							for (CFIndex j = 0; j < CFArrayGetCount(array); j++) {
								CFDictionaryRef dict_subj = (CFDictionaryRef)CFArrayGetValueAtIndex(array, j);
								if (dict_subj) {
									CFTypeRef subj_lbl = CFDictionaryGetValue(dict_subj, kSecPropertyKeyLabel);
									if (CFEqual(subj_lbl, kSecOIDOrganizationalUnitName)) {
										CFStringRef ou = (CFStringRef)CFDictionaryGetValue(dict_subj, kSecPropertyKeyValue);
										if (ou) {
											NSString *ns_name = (__bridge NSString *)name;
											NSString *ns_ou = (__bridge NSString *)ou;
											out[String::utf8([ns_name UTF8String])] = String::utf8([ns_ou UTF8String]);
											break;
										}
									}
								}
							}
						}
					}
					CFRelease(name);
				}
				CFRelease(values);
			}
		}
		CFRelease(match);
	}
	CFRelease(codesign_oid_data);

	return out;
}
