#ifndef _STDIO_H
#define _STDIO_H

#include "FILE.h"

/* Standard streams.  */
extern FILE *stdin;		/* Standard input stream.  */
extern FILE *stdout;		/* Standard output stream.  */
extern FILE *stderr;		/* Standard error output stream.  */
/* C89/C99 say they're macros.  Make them happy.  */
#define stdin stdin
#define stdout stdout
#define stderr stderr

/* Formatted output (host code only: such calls are not allowed in kernels). */
extern int printf  (const char* __format, ...);
extern int fprintf (FILE* __stream, const char* __format, ...);
extern int sprintf (char* __s, const char* __format, ...);
extern int snprintf(char* __s, unsigned long __maxlen, const char* __format, ...);
extern int puts    (const char* __s);
extern int fflush  (FILE* __stream);

/* Remove file FILENAME.  */
extern int remove (const char *__filename);
/* Rename file OLD to NEW.  */
extern int rename (const char *__old, const char *__new);

#endif
